"""Fine-tune the app's CRAFT (craft_mlt_25k architecture) on corrected pages.

Correction-aware self-distillation:

* Targets come from ``targets.build_page_target``: the region score each page
  was detected with, edited where the user deleted nodes or drew boxes.
* Each step samples crops at the page's inference scale (``images_resized``,
  no rescaling), most of them centred on an edit.
* Outside the edit mask, the target is a frozen copy of the starting model run
  on the *same* crop, so unedited regions start at zero loss and any drift is
  pulled back (no crop-border mismatch with a full-page teacher).
* Loss = mean squared error over edit pixels + ``distill_weight`` x mean
  squared error over the remaining active pixels (teacher or student score
  above ``active_floor``) + ``keep_weight`` x mean squared error over kept-node
  basins (region channel only; the pipeline never reads the affinity channel).
* The full model trains: head and decoder at ``lr``, backbone at
  ``backbone_lr``, with warmup and a cosine schedule. BatchNorm running
  statistics stay frozen (tiny batches from a few pages).
* Equivariance augmentation: a share ``aug_prob`` of each batch is rotated
  (+-``aug_rot_deg``) and shifted (+-``aug_shift_px`` image px); the student
  must output the equally transformed target of the un-augmented crop.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .detection import load_craft, loadImage, region_score
from .pages import PageAnnotation
from .targets import PageTarget, TargetConfig, build_page_target, recorded

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]) * 255.0
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]) * 255.0


@dataclass(kw_only=True)
class RecipeConfig:
    """Training settings; the production values are in ``recipes.recipe_config``. Fields declared
    with ``recorded`` keep the only value the code implements and appear in training reports."""

    steps: int
    steps_per_extra_page: int = recorded(0)
    max_steps: int = recorded(0)
    batch_size: int
    crop_px: int  # image pixels, even
    edit_crop_prob: float  # share of crops centred on an edit
    trainable: str = recorded("full")
    lr: float  # head and decoder
    backbone_lr: float
    weight_decay: float
    warmup_steps: int
    schedule: str = recorded("cosine")
    distill_weight: float
    distill_mode: str = recorded("active")
    active_floor: float  # distillation pixels: teacher or student score above this
    keep_weight: float  # mean-squared term over kept-node basins (human-verified peaks)
    edit_balance: bool = recorded(False)
    edit_norm: str = recorded("pixel")
    positive_edit_floor: float = recorded(0.1)
    color_jitter: float
    scale_jitter: float = recorded(0.0)
    ema_decay: float = recorded(0.0)
    aug_prob: float
    aug_rot_deg: float
    aug_shift_px: float
    cover_weight: float = recorded(0.0)
    anchor: str = recorded("crop")
    page_anchor_margin: int = recorded(24)
    amp: bool
    seed: int
    target: TargetConfig


@dataclass
class PreparedPage:
    page: PageAnnotation
    image: np.ndarray  # uint8 RGB (H, W, 3)
    target: PageTarget
    edit_centers: np.ndarray  # (K, 2) heatmap x, y


def prepare_page(
    page: PageAnnotation, teacher_model, device, target_config: TargetConfig, detection_map: np.ndarray | None = None
) -> PreparedPage:
    """``detection_map``: the region score the page's raw nodes were extracted
    from (stored at detection time). Without it, ``teacher_model`` recomputes it."""
    image = loadImage(str(page.image_path))
    if detection_map is not None:
        teacher = np.asarray(detection_map, dtype=np.float32)
        if teacher.shape != page.heatmap_shape:
            raise ValueError(f"{page.manuscript}/{page.page_id}: detection map {teacher.shape} != {page.heatmap_shape}")
    else:
        teacher = region_score(teacher_model, image, device)
    target = build_page_target(page, teacher, target_config)
    labels, n = ndimage.label(target.edit_mask)
    centers = np.array(ndimage.center_of_mass(target.edit_mask, labels, range(1, n + 1))) if n else np.zeros((0, 2))
    centers = centers[:, ::-1] if len(centers) else centers.reshape(0, 2)  # (row, col) -> (x, y)
    return PreparedPage(page, image, target, centers)


def _set_trainable(model) -> list[dict]:
    """The whole model trains: head and decoder at ``lr``, the backbone at ``backbone_lr``."""
    for p in model.parameters():
        p.requires_grad = False
    head_decoder = list(model.conv_cls.parameters()) + [
        p for name in ("upconv1", "upconv2", "upconv3", "upconv4") for p in getattr(model, name).parameters()
    ]
    backbone = list(model.basenet.parameters())
    for p in head_decoder + backbone:
        p.requires_grad = True
    return [{"params": head_decoder, "lr_key": "lr"}, {"params": backbone, "lr_key": "backbone_lr"}]


def _freeze_bn(model) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def _sample_crop(prepared: PreparedPage, cfg: RecipeConfig, rng: np.random.Generator) -> tuple[int, int]:
    h, w = prepared.image.shape[:2]
    c = int(cfg.crop_px)
    max_y, max_x = max(0, h - c), max(0, w - c)
    if len(prepared.edit_centers) and rng.random() < cfg.edit_crop_prob:
        cx, cy = prepared.edit_centers[rng.integers(len(prepared.edit_centers))] * 2.0
        cx += rng.uniform(-c / 4, c / 4)
        cy += rng.uniform(-c / 4, c / 4)
        x0, y0 = int(cx - c / 2), int(cy - c / 2)
    else:
        x0, y0 = int(rng.integers(0, max_x + 1)), int(rng.integers(0, max_y + 1))
    x0 = int(np.clip(x0, 0, max_x)) // 2 * 2
    y0 = int(np.clip(y0, 0, max_y)) // 2 * 2
    return x0, y0


def _crop_batch(pages: list[PreparedPage], cfg: RecipeConfig, rng: np.random.Generator):
    """``(images, targets, edits, keeps, valid)`` of one batch; masks are False outside the page."""
    c, hc = cfg.crop_px, cfg.crop_px // 2
    images = np.full((cfg.batch_size, c, c, 3), 255, dtype=np.uint8)
    targets = np.zeros((cfg.batch_size, hc, hc), dtype=np.float32)
    edits = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    keeps = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    valid = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    for b in range(cfg.batch_size):
        prepared = pages[int(rng.integers(len(pages)))]
        x0, y0 = _sample_crop(prepared, cfg, rng)
        img = np.empty((c, c, 3), dtype=np.uint8)
        patch = prepared.image[y0 : y0 + c, x0 : x0 + c]
        if patch.shape[0] < c or patch.shape[1] < c:  # pad with the page median colour
            img[:] = np.median(prepared.image.reshape(-1, 3), axis=0).astype(np.uint8)
        img[: patch.shape[0], : patch.shape[1]] = patch
        hy, hx = y0 // 2, x0 // 2
        t = prepared.target.target[hy : hy + hc, hx : hx + hc]
        images[b] = img
        targets[b, : t.shape[0], : t.shape[1]] = t
        edits[b, : t.shape[0], : t.shape[1]] = prepared.target.edit_mask[hy : hy + hc, hx : hx + hc]
        if prepared.target.keep_mask is not None:
            keeps[b, : t.shape[0], : t.shape[1]] = prepared.target.keep_mask[hy : hy + hc, hx : hx + hc]
        valid[b, : t.shape[0], : t.shape[1]] = True
    return images, targets, edits, keeps, valid


def _affine_thetas(n: int, cfg: RecipeConfig, rng: np.random.Generator, crop_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample 2x3 affine matrices (normalized coords, output -> input) and a selection mask."""
    sel = rng.random(n) < cfg.aug_prob
    thetas = np.tile(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), (n, 1, 1))
    for i in np.flatnonzero(sel):
        a = np.deg2rad(rng.uniform(-cfg.aug_rot_deg, cfg.aug_rot_deg)) if cfg.aug_rot_deg > 0 else 0.0
        tx, ty = (rng.uniform(-cfg.aug_shift_px, cfg.aug_shift_px, 2) * 2.0 / crop_px) if cfg.aug_shift_px > 0 else (0.0, 0.0)
        thetas[i] = [[np.cos(a), -np.sin(a), tx], [np.sin(a), np.cos(a), ty]]
    return thetas, sel


def _warp(t: torch.Tensor, grid: torch.Tensor, mode: str, padding: str) -> torch.Tensor:
    return F.grid_sample(t, grid, mode=mode, padding_mode=padding, align_corners=False)


def _to_input(images_uint8: np.ndarray, device, jitter: float, rng: np.random.Generator) -> torch.Tensor:
    x = torch.from_numpy(images_uint8).to(device).float()  # B, H, W, 3 (0..255)
    if jitter > 0:
        b = x.shape[0]
        contrast = torch.from_numpy(rng.uniform(1 - jitter, 1 + jitter, (b, 1, 1, 1))).float().to(device)
        brightness = torch.from_numpy(rng.uniform(-jitter, jitter, (b, 1, 1, 1)) * 255).float().to(device)
        gain = torch.from_numpy(rng.uniform(1 - jitter / 3, 1 + jitter / 3, (b, 1, 1, 3))).float().to(device)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * contrast + mean + brightness) * gain
        x = x.clamp(0, 255)
    x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    return x.permute(0, 3, 1, 2).contiguous()


def _lr_factor(step: int, total: int, cfg: RecipeConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def finetune(
    pages: list[PageAnnotation],
    cfg: RecipeConfig,
    device,
    init_checkpoint=None,
    teacher_checkpoint=None,
    log_every: int = 50,
    log=print,
    detection_maps: dict | None = None,
):
    """Return (state_dict, report, model) of a CRAFT fine-tuned on ``pages``.

    ``detection_maps`` maps ``"<manuscript>/<page_id>"`` to the float region
    score each page was detected with; missing pages are recomputed with the
    teacher (``teacher_checkpoint``, default: the original CRAFT)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t_start = time.time()

    teacher = load_craft(teacher_checkpoint, device)  # targets + distillation anchor
    for p in teacher.parameters():
        p.requires_grad = False
    maps = detection_maps or {}
    prepared = [
        prepare_page(page, teacher, device, cfg.target, maps.get(f"{page.manuscript}/{page.page_id}")) for page in pages
    ]
    t_prep = time.time() - t_start

    student = load_craft(init_checkpoint, device) if init_checkpoint is not None else copy.deepcopy(teacher)
    groups = _set_trainable(student)
    lr_of = {"lr": cfg.lr, "backbone_lr": cfg.backbone_lr}
    optimizer = torch.optim.Adam(
        [{"params": g["params"], "lr": lr_of[g["lr_key"]], "base_lr": lr_of[g["lr_key"]]} for g in groups],
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and torch.device(device).type == "cuda")
    total = cfg.steps
    history = []
    student.train()
    _freeze_bn(student)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(total):
        factor = _lr_factor(step, total, cfg)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        images, targets, edits, keeps, valid = _crop_batch(prepared, cfg, rng)
        x = _to_input(images, device, cfg.color_jitter, rng)
        t = torch.from_numpy(targets).to(device)
        e = torch.from_numpy(edits).to(device)
        v = torch.from_numpy(valid).to(device)
        kp = torch.from_numpy(keeps).to(device)
        thetas = None
        if cfg.aug_prob > 0:  # never draws from rng otherwise
            thetas, sel = _affine_thetas(x.shape[0], cfg, rng, cfg.crop_px)
            if not sel.any():
                thetas = None
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=cfg.amp):
            with torch.no_grad():
                anchor = teacher(x)[..., 0].float().clamp(0, 1)
            x_in = x
            if thetas is not None:
                # Student sees T x; target, anchor and masks are warped by the same T.
                th = torch.from_numpy(thetas).to(device)
                x_in = _warp(x, F.affine_grid(th, list(x.shape), align_corners=False), "bilinear", "reflection")
                grid_map = F.affine_grid(th, [x.shape[0], 1, t.shape[1], t.shape[2]], align_corners=False)
                t = _warp(t[:, None], grid_map, "bilinear", "zeros")[:, 0]
                anchor = _warp(anchor[:, None].float(), grid_map, "bilinear", "zeros")[:, 0]
                masks = _warp(torch.stack([e, v, kp], 1).float(), grid_map, "nearest", "zeros") > 0.5
                e, v, kp = masks[:, 0], masks[:, 1], masks[:, 2]
            pred = student(x_in)[..., 0].float()
        goal = torch.where(e, t, anchor)
        err = (pred - goal) ** 2
        edit_px = e & v
        rest_px = (~e) & v & (torch.maximum(anchor, pred.detach()) > cfg.active_floor)
        loss_edit = err[edit_px].mean() if edit_px.any() else err.sum() * 0.0
        loss_rest = err[rest_px].mean() if rest_px.any() else err.sum() * 0.0
        loss = loss_edit + cfg.distill_weight * loss_rest
        if cfg.keep_weight > 0:
            keep_px = kp & v & ~e
            if keep_px.any():
                loss = loss + cfg.keep_weight * err[keep_px].mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % log_every == 0 or step == total - 1:
            history.append({"step": step, "loss": float(loss), "edit": float(loss_edit), "rest": float(loss_rest)})
            if log:
                log(f"step {step:4d}/{total} loss {float(loss):.5f} edit {float(loss_edit):.5f} rest {float(loss_rest):.6f}")
    student.eval()
    report = {
        "config": asdict(cfg),
        "pages": [f"{p.manuscript}/{p.page_id}" for p in pages],
        "edit_counts": [pp.target.counts for pp in prepared],
        "steps": total,
        "prepare_seconds": t_prep,
        "train_seconds": time.time() - t_start - t_prep,
        "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / 2**30) if torch.device(device).type == "cuda" else 0.0,
        "history": history,
    }
    state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    del teacher
    return state, report, student
