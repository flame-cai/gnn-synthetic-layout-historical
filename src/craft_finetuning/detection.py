"""Run a CRAFT checkpoint exactly as the app does at upload.

``detect_page`` reproduces ``segment_graph.images2points`` for one page:
full ``images_resized`` image in, float region score and peaks out, using the
same normalization, peak threshold (0.4 of the page's min-max range) and
``min_distance``.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import torch

_SRC_ROOT = Path(__file__).resolve().parents[1]

# Load src/gnn_inference/segmentation under a private package name. Importing
# it as ``gnn_inference.segmentation`` would cache ``gnn_inference`` as the
# src namespace package and shadow app/gnn_inference.py for any later
# ``from gnn_inference import ...`` in the same process (app, harness).
_ALIAS = "craft_finetuning._segmentation"
if _ALIAS not in sys.modules:
    _package = types.ModuleType(_ALIAS)
    _package.__path__ = [str(_SRC_ROOT / "gnn_inference" / "segmentation")]
    sys.modules[_ALIAS] = _package
_craft = importlib.import_module(f"{_ALIAS}.craft")
_segment_graph = importlib.import_module(f"{_ALIAS}.segment_graph")
_utils = importlib.import_module(f"{_ALIAS}.utils")
CRAFT = _craft.CRAFT
copyStateDict = _craft.copyStateDict
normalizeMeanVariance = _craft.normalizeMeanVariance
heatmap_to_pointcloud = _segment_graph.heatmap_to_pointcloud
loadImage = _utils.loadImage

REPO_ROOT = _SRC_ROOT.parent
ORIGINAL_CHECKPOINT = REPO_ROOT / "app" / "segmentation" / "pretrained_unet_craft" / "craft_mlt_25k.pth"
MIN_PEAK_VALUE = 0.4


def load_craft(checkpoint: str | Path | dict | None = None, device: torch.device | str = "cpu") -> CRAFT:
    model = CRAFT()
    if isinstance(checkpoint, dict):
        state = checkpoint
    else:
        state = torch.load(checkpoint or ORIGINAL_CHECKPOINT, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
    model.load_state_dict(copyStateDict(state))
    return model.to(device).eval()


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.transpose(normalizeMeanVariance(image_rgb), (2, 0, 1)).copy())


@torch.no_grad()
def _region_score_single(model: CRAFT, image_rgb: np.ndarray, device: torch.device | str) -> np.ndarray:
    x = image_to_tensor(image_rgb).unsqueeze(0).to(device)
    y = model(x)
    return y[0, :, :, 0].float().cpu().numpy()


@torch.no_grad()
def region_score(model: CRAFT, image_rgb: np.ndarray, device: torch.device | str, tta_shift: int = 0) -> np.ndarray:
    """Region score of one image, (H // 2, W // 2).

    ``tta_shift`` = s > 0 (even, image px; iteration 6) averages the score over
    the 4 phase shifts (0 | s, 0 | s): the image is padded by s at the top / left
    with its median colour, detected, and the output cropped back by s / 2. CRAFT
    is not equivariant to sub-stride shifts, so this removes the aliasing
    randomness from the map. 0 (default) is a single plain pass.
    """
    s = int(tta_shift)
    if s <= 0:
        return _region_score_single(model, image_rgb, device)
    if s % 2:
        raise ValueError(f"tta_shift must be even, got {s}")
    h, w = image_rgb.shape[:2]
    med = np.median(image_rgb.reshape(-1, 3), axis=0).astype(image_rgb.dtype)
    acc = None
    for dy in (0, s):
        for dx in (0, s):
            img = np.empty((h + dy, w + dx, 3), dtype=image_rgb.dtype)
            img[:] = med
            img[dy:, dx:] = image_rgb
            out = _region_score_single(model, img, device)[dy // 2 : dy // 2 + h // 2, dx // 2 : dx // 2 + w // 2]
            acc = out if acc is None else acc + out
    return acc / 4.0


def peaks_from_score(score: np.ndarray, min_distance: int) -> np.ndarray:
    return heatmap_to_pointcloud(score, min_peak_value=MIN_PEAK_VALUE, min_distance=min_distance)


def detect_page(model: CRAFT, image_path: str | Path, min_distance: int, device) -> tuple[np.ndarray, np.ndarray]:
    image = loadImage(str(image_path))
    score = region_score(model, image, device)
    return score, peaks_from_score(score, min_distance)
