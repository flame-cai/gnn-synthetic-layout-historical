"""GPU selection for the app's CRAFT detection and fine-tuning.

The CRAFT model and the heatmap-to-points conversion the app runs live in
``src/gnn_inference/segmentation`` (loaded by ``src/craft_finetuning/detection.py``);
the pretrained weights are ``pretrained_unet_craft/craft_mlt_25k.pth`` here.
"""
import os

import torch


def get_least_used_gpu():
    """
    Returns torch.device for the visible GPU with the least memory usage.
    Falls back to CPU if CUDA is unavailable, and to cuda:0 if NVML is.
    NVML numbers every GPU on the machine while torch numbers only the visible
    ones (CUDA_VISIBLE_DEVICES), so the choice is made among the visible GPUs
    and returned as a torch index.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")

    try:
        import pynvml
        pynvml.nvmlInit()

        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            # NVML index of torch device 0, 1, ... (a GPU UUID here raises and falls back to cuda:0)
            nvml_indices = [int(entry) for entry in visible.split(",") if entry.strip()]
        else:
            nvml_indices = list(range(pynvml.nvmlDeviceGetCount()))
        nvml_indices = nvml_indices[: torch.cuda.device_count()]
        min_used_mem = float("inf")
        best_gpu = 0

        for torch_index, nvml_index in enumerate(nvml_indices):
            handle = pynvml.nvmlDeviceGetHandleByIndex(nvml_index)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            used_mem = mem_info.used  # bytes
            if used_mem < min_used_mem:
                min_used_mem = used_mem
                best_gpu = torch_index

        pynvml.nvmlShutdown()
        return torch.device(f"cuda:{best_gpu}")

    except Exception as e:
        # If NVML fails for any reason, default to cuda:0
        print(f"[Warning] GPU auto-selection failed: {e}")
        return torch.device("cuda:0")
