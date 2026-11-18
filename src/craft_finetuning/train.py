"""Fine-tune the app's CRAFT (craft_mlt_25k architecture) on corrected pages.

Recipe ("correction-aware self-distillation"):

* Targets come from ``targets.build_page_target``: the original model's region
  score, edited where the user deleted or added nodes.
* Each step samples crops at the page's inference scale (``images_resized``,
  no rescaling), most of them centred on an edit.
* Outside the edit mask, the target is a frozen copy of the starting model run
  on the *same* crop, so unedited regions start at zero loss and any drift is
  pulled back (no crop-border mismatch with a full-page teacher).
* Loss = mean squared error over edit pixels + ``distill_weight`` x mean
  squared error over the remaining pixels (region channel only; the pipeline
  never reads the affinity channel).
* BatchNorm running statistics stay frozen (tiny batches from 1-3 pages).
* Optional equivariance augmentation (``aug_prob``, off by default): the
  student sees a rotated / shifted crop and must output the equally
  transformed target of the original crop.
* Optional ink coverage (``cover_weight`` > 0 with ``target.cover_mode``; off by
  default, Experiment C recipe search 2026-11-16): the cover pixels
  (``PageTarget.cover_mask``) take their target instead of the anchor and get a
  mean-squared term of their own; they leave the distillation term.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .detection import load_craft, loadImage, region_score
from .pages import PageAnnotation
from .targets import PageTarget, TargetConfig, build_page_target

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]) * 255.0
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]) * 255.0


@dataclass
class RecipeConfig:
    steps: int = 300
    steps_per_extra_page: int = 0
    max_steps: int = 0  # cap on total steps (0 = no cap); keeps a production step bounded
    batch_size: int = 4
    crop_px: int = 768  # image pixels, even
    edit_crop_prob: float = 0.75
    trainable: str = "decoder"  # head | decoder | decoder+slice4 | full
    lr: float = 1e-4
    backbone_lr: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 20
    schedule: str = "cosine"  # cosine | constant
    distill_weight: float = 1.0
    distill_mode: str = "active"  # active: mean over pixels where teacher or student > active_floor; mean: all pixels
    active_floor: float = 0.05
    keep_weight: float = 0.0  # >0: extra mean-squared term over kept-node basins (human-verified peaks)
    edit_balance: bool = False  # True: mean over positive edit px + mean over negative edit px
    # "pixel" (default): the edit term is a mean over edit pixels and the kept-peak term a mean over
    # kept-basin pixels. "decision" (research, Experiment C round 4): every edit region and every
    # kept-peak basin of the batch is one unit; the mean of the units' own mean errors replaces both
    # terms, so an edit weighs as much as one verified character (not as much as all of them).
    edit_norm: str = "pixel"
    positive_edit_floor: float = 0.1
    color_jitter: float = 0.15
    scale_jitter: float = 0.0  # crops resampled by a factor in [1-j, 1+j] (augmentation only)
    ema_decay: float = 0.0  # >0: return an exponential moving average of the trained weights
    # Equivariance augmentation (iteration 6): a share ``aug_prob`` of each batch
    # is rotated (+-aug_rot_deg) and shifted (+-aug_shift_px image px); the student
    # must output the equally rotated / shifted target of the UN-augmented crop
    # (teacher anchor and edits computed in the original frame), f(T x) = T g(x).
    # aug_prob 0 (default) draws no random numbers, so training is unchanged.
    aug_prob: float = 0.0
    aug_rot_deg: float = 0.0
    aug_shift_px: float = 0.0
    # Ink coverage (Experiment C recipe search, 2026-11-16): weight of the mean-squared term
    # over the cover pixels of ``target.cover_mode``; 0 (default) leaves training unchanged.
    cover_weight: float = 0.0
    # Where the unedited target comes from. "crop" (default, used in production):
    # a frozen copy of the starting model run on the same crop; production starts
    # from and anchors to the manuscript's active checkpoint, while edit targets
    # come from each page's stored detection map (``detection_maps``). "page": the
    # page's full-page detection map with a crop-border margin ignored. Rejected
    # 2026-11-11: CRAFT's receptive field spans most of a 768 px crop, so even at
    # lr 0 the crop-vs-page mismatch (MSE 0.006) exceeds training drift.
    anchor: str = "crop"
    page_anchor_margin: int = 24
    amp: bool = True
    seed: int = 1111
    target: TargetConfig = field(default_factory=TargetConfig)

    def total_steps(self, n_pages: int) -> int:
        total = int(self.steps + self.steps_per_extra_page * max(0, n_pages - 1))
        return min(total, int(self.max_steps)) if self.max_steps else total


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
    target = build_page_target(page, teacher, target_config, image=image if target_config.cover_mode else None)
    labels, n = ndimage.label(target.edit_mask)
    centers = np.array(ndimage.center_of_mass(target.edit_mask, labels, range(1, n + 1))) if n else np.zeros((0, 2))
    centers = centers[:, ::-1] if len(centers) else centers.reshape(0, 2)  # (row, col) -> (x, y)
    return PreparedPage(page, image, target, centers)


def _set_trainable(model, scope: str) -> list[dict]:
    for p in model.parameters():
        p.requires_grad = False
    head = list(model.conv_cls.parameters())
    decoder = [p for name in ("upconv1", "upconv2", "upconv3", "upconv4") for p in getattr(model, name).parameters()]
    backbone_late = list(model.basenet.slice4.parameters()) + list(model.basenet.slice5.parameters())
    backbone_all = list(model.basenet.parameters())
    groups = {"head": [(head, "lr")]}
    groups["decoder"] = [(head + decoder, "lr")]
    groups["decoder+slice4"] = [(head + decoder, "lr"), (backbone_late, "backbone_lr")]
    groups["full"] = [(head + decoder, "lr"), (backbone_all, "backbone_lr")]
    if scope not in groups:
        raise ValueError(f"unknown trainable scope {scope!r}")
    out = []
    for params, key in groups[scope]:
        for p in params:
            p.requires_grad = True
        out.append({"params": params, "lr_key": key})
    return out


def _freeze_bn(model) -> None:
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def _sample_crop(prepared: PreparedPage, cfg: RecipeConfig, rng: np.random.Generator, c: int | None = None) -> tuple[int, int]:
    h, w = prepared.image.shape[:2]
    c = int(c or cfg.crop_px)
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
    c, hc = cfg.crop_px, cfg.crop_px // 2
    images = np.full((cfg.batch_size, c, c, 3), 255, dtype=np.uint8)
    targets = np.zeros((cfg.batch_size, hc, hc), dtype=np.float32)
    edits = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    keeps = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    valid = np.zeros((cfg.batch_size, hc, hc), dtype=bool)
    covers = np.zeros((cfg.batch_size, hc, hc), dtype=bool) if cfg.cover_weight > 0 else None
    units = np.zeros((cfg.batch_size, hc, hc), dtype=np.int32) if cfg.edit_norm == "decision" else None
    unit_offset = 0
    for b in range(cfg.batch_size):
        prepared = pages[int(rng.integers(len(pages)))]
        cs = c
        if cfg.scale_jitter > 0:
            factor = rng.uniform(1.0 - cfg.scale_jitter, 1.0 + cfg.scale_jitter)
            cs = max(64, int(round(c / factor / 2.0)) * 2)
        hcs = cs // 2
        x0, y0 = _sample_crop(prepared, cfg, rng, cs)
        img = np.empty((cs, cs, 3), dtype=np.uint8)
        patch = prepared.image[y0 : y0 + cs, x0 : x0 + cs]
        if patch.shape[0] < cs or patch.shape[1] < cs:  # pad with the page median colour
            img[:] = np.median(prepared.image.reshape(-1, 3), axis=0).astype(np.uint8)
        img[: patch.shape[0], : patch.shape[1]] = patch
        hy, hx = y0 // 2, x0 // 2
        tgt = np.zeros((hcs, hcs), np.float32)
        edt = np.zeros((hcs, hcs), bool)
        kep = np.zeros((hcs, hcs), bool)
        val = np.zeros((hcs, hcs), bool)
        cov = np.zeros((hcs, hcs), bool)
        t = prepared.target.target[hy : hy + hcs, hx : hx + hcs]
        tgt[: t.shape[0], : t.shape[1]] = t
        edt[: t.shape[0], : t.shape[1]] = prepared.target.edit_mask[hy : hy + hcs, hx : hx + hcs]
        if prepared.target.keep_mask is not None:
            kep[: t.shape[0], : t.shape[1]] = prepared.target.keep_mask[hy : hy + hcs, hx : hx + hcs]
        if covers is not None and prepared.target.cover_mask is not None:
            cov[: t.shape[0], : t.shape[1]] = prepared.target.cover_mask[hy : hy + hcs, hx : hx + hcs]
        val[: t.shape[0], : t.shape[1]] = True
        if cs != c:  # scale augmentation: resample image and targets together
            img = cv2.resize(img, (c, c), interpolation=cv2.INTER_LINEAR)
            tgt = cv2.resize(tgt, (hc, hc), interpolation=cv2.INTER_LINEAR)
            edt = cv2.resize(edt.astype(np.uint8), (hc, hc), interpolation=cv2.INTER_NEAREST).astype(bool)
            kep = cv2.resize(kep.astype(np.uint8), (hc, hc), interpolation=cv2.INTER_NEAREST).astype(bool)
            val = cv2.resize(val.astype(np.uint8), (hc, hc), interpolation=cv2.INTER_NEAREST).astype(bool)
            cov = cv2.resize(cov.astype(np.uint8), (hc, hc), interpolation=cv2.INTER_NEAREST).astype(bool)
        images[b] = img
        targets[b] = tgt
        edits[b] = edt
        keeps[b] = kep
        valid[b] = val
        if covers is not None:
            covers[b] = cov
        if units is not None:  # edit regions, then kept basins outside edits, numbered across the batch
            n_edit, edit_labels = cv2.connectedComponents((edt & val).astype(np.uint8), connectivity=8)
            n_keep, keep_labels = cv2.connectedComponents((kep & val & ~edt).astype(np.uint8), connectivity=8)
            unit = np.zeros(edt.shape, dtype=np.int32)
            unit[edit_labels > 0] = edit_labels[edit_labels > 0] + unit_offset
            unit_offset += n_edit - 1
            unit[keep_labels > 0] = keep_labels[keep_labels > 0] + unit_offset
            unit_offset += n_keep - 1
            units[b] = unit
    if units is not None:
        return images, targets, edits, keeps, valid, covers, units
    if covers is not None:
        return images, targets, edits, keeps, valid, covers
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
    if cfg.schedule == "constant":
        return 1.0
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
    groups = _set_trainable(student, cfg.trainable)
    lr_of = {"lr": cfg.lr, "backbone_lr": cfg.backbone_lr}
    optimizer = torch.optim.Adam(
        [{"params": g["params"], "lr": lr_of[g["lr_key"]], "base_lr": lr_of[g["lr_key"]]} for g in groups],
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and torch.device(device).type == "cuda")
    total = cfg.total_steps(len(pages))
    history = []
    student.train()
    _freeze_bn(student)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ema = (
        {name: p.detach().clone().float() for name, p in student.named_parameters() if p.requires_grad}
        if cfg.ema_decay > 0
        else None
    )
    for step in range(total):
        factor = _lr_factor(step, total, cfg)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        batch = _crop_batch(prepared, cfg, rng)
        images, targets, edits, keeps, valid = batch[:5]
        x = _to_input(images, device, cfg.color_jitter, rng)
        t = torch.from_numpy(targets).to(device)
        e = torch.from_numpy(edits).to(device)
        v = torch.from_numpy(valid).to(device)
        kp = torch.from_numpy(keeps).to(device)
        cv = torch.from_numpy(batch[5]).to(device) if len(batch) > 5 and batch[5] is not None else None  # cover pixels
        un = torch.from_numpy(batch[6]).to(device).long() if len(batch) > 6 else None  # decision units (edit_norm "decision")
        thetas = None
        if cfg.aug_prob > 0:  # never draws from rng otherwise
            thetas, sel = _affine_thetas(x.shape[0], cfg, rng, cfg.crop_px)
            if not sel.any():
                thetas = None
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16, enabled=cfg.amp):
            if cfg.anchor == "crop":
                with torch.no_grad():
                    anchor = teacher(x)[..., 0].float().clamp(0, 1)
            x_in = x
            if thetas is not None:
                # Student sees T x; target, anchor and masks are warped by the same T.
                th = torch.from_numpy(thetas).to(device)
                x_in = _warp(x, F.affine_grid(th, list(x.shape), align_corners=False), "bilinear", "reflection")
                grid_map = F.affine_grid(th, [x.shape[0], 1, t.shape[1], t.shape[2]], align_corners=False)
                t = _warp(t[:, None], grid_map, "bilinear", "zeros")[:, 0]
                if cfg.anchor == "crop":
                    anchor = _warp(anchor[:, None].float(), grid_map, "bilinear", "zeros")[:, 0]
                if cv is None:
                    masks = _warp(torch.stack([e, v, kp], 1).float(), grid_map, "nearest", "zeros") > 0.5
                    e, v, kp = masks[:, 0], masks[:, 1], masks[:, 2]
                else:
                    masks = _warp(torch.stack([e, v, kp, cv], 1).float(), grid_map, "nearest", "zeros") > 0.5
                    e, v, kp, cv = masks[:, 0], masks[:, 1], masks[:, 2], masks[:, 3]
                if un is not None:
                    un = _warp(un[:, None].float(), grid_map, "nearest", "zeros")[:, 0].round().long()
            pred = student(x_in)[..., 0].float()
        if cfg.anchor == "crop":
            goal = torch.where(e, t, anchor) if cv is None else torch.where(e | cv, t, anchor)
            rest_valid = v
        elif cfg.anchor == "page":
            anchor = t  # page-level detection map, already edited inside the edit mask
            goal = t
            m = cfg.page_anchor_margin
            interior = torch.zeros_like(v)
            interior[:, m : v.shape[1] - m, m : v.shape[2] - m] = True
            rest_valid = v & interior
        else:
            raise ValueError(f"unknown anchor {cfg.anchor!r}")
        err = (pred - goal) ** 2
        edit_px = e & v
        rest_px = (~e) & rest_valid
        if cv is not None:
            rest_px = rest_px & ~cv
        if cfg.distill_mode == "active":
            rest_px = rest_px & (torch.maximum(anchor, pred.detach()) > cfg.active_floor)
        if cfg.edit_balance:
            pos_px = edit_px & (t > cfg.positive_edit_floor)
            neg_px = edit_px & ~(t > cfg.positive_edit_floor)
            loss_edit = err.sum() * 0.0
            if pos_px.any():
                loss_edit = loss_edit + err[pos_px].mean()
            if neg_px.any():
                loss_edit = loss_edit + err[neg_px].mean()
        else:
            loss_edit = err[edit_px].mean() if edit_px.any() else err.sum() * 0.0
        loss_rest = err[rest_px].mean() if rest_px.any() else err.sum() * 0.0
        if un is not None:  # edit_norm "decision": one weight per decision (edit region or kept basin)
            unit_px = (un > 0) & v
            if cv is not None:
                unit_px = unit_px & ~cv
            loss_edit = err.sum() * 0.0
            if unit_px.any():
                ids = un[unit_px]
                count = int(ids.max().item()) + 1
                sums = torch.zeros(count, device=err.device, dtype=err.dtype).scatter_add_(0, ids, err[unit_px])
                sizes = torch.zeros(count, device=err.device, dtype=err.dtype).scatter_add_(0, ids, torch.ones_like(err[unit_px]))
                present = sizes > 0
                loss_edit = (sums[present] / sizes[present]).mean()
            loss = loss_edit + cfg.distill_weight * loss_rest
        else:
            loss = loss_edit + cfg.distill_weight * loss_rest
        if cfg.keep_weight > 0 and un is None:
            keep_px = kp & v & ~e
            if cv is not None:
                keep_px = keep_px & ~cv  # cover pixels have their own term (and goal)
            if keep_px.any():
                loss = loss + cfg.keep_weight * err[keep_px].mean()
        loss_cover = None
        if cv is not None:
            cover_px = cv & v & ~e
            if cover_px.any():
                loss_cover = err[cover_px].mean()
                loss = loss + cfg.cover_weight * loss_cover
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            decay = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for name, p in student.named_parameters():
                    if name in ema:
                        ema[name].mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)
        if step % log_every == 0 or step == total - 1:
            history.append({"step": step, "loss": float(loss), "edit": float(loss_edit), "rest": float(loss_rest),
                            **({"cover": float(loss_cover)} if loss_cover is not None else {})})
            if log:
                log(f"step {step:4d}/{total} loss {float(loss):.5f} edit {float(loss_edit):.5f} rest {float(loss_rest):.6f}")
    if ema is not None:
        with torch.no_grad():
            for name, p in student.named_parameters():
                if name in ema:
                    p.copy_(ema[name].to(p.dtype))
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
