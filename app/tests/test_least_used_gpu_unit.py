"""The CRAFT detector's GPU choice must be a device torch can see.

`segmentation.segment_graph.get_least_used_gpu` picks the GPU with the least used
memory through NVML, which numbers every GPU on the machine, and returns a torch
device. Torch numbers only the GPUs in `CUDA_VISIBLE_DEVICES`, so with
`CUDA_VISIBLE_DEVICES=1` it used to return `cuda:1` where torch has only `cuda:0`,
and uploading a manuscript failed while loading the detector.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent
for path in (str(APP_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import torch  # noqa: E402

from segmentation.segment_graph import get_least_used_gpu  # noqa: E402


def fake_nvml(used_by_index):
    """A pynvml stand-in whose GPU i has used_by_index[i] bytes in use."""
    return SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: len(used_by_index),
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(used=used_by_index[handle]),
    )


class LeastUsedGpuTests(unittest.TestCase):
    def choose(self, used_by_index, visible, torch_count):
        environ = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        if visible is not None:
            environ["CUDA_VISIBLE_DEVICES"] = visible
        with mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.dict(sys.modules, {"pynvml": fake_nvml(used_by_index)}), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "device_count", return_value=torch_count):
            return get_least_used_gpu()

    def test_all_gpus_visible_picks_the_least_used(self):
        self.assertEqual(self.choose([10, 50, 5], None, 3), torch.device("cuda:2"))

    def test_the_choice_is_among_the_visible_gpus_as_a_torch_index(self):
        # physical GPUs 1 and 2 are torch's cuda:0 and cuda:1; physical 0 is not visible
        self.assertEqual(self.choose([1, 50, 5], "1,2", 2), torch.device("cuda:1"))
        self.assertEqual(self.choose([1, 5, 50], "1,2", 2), torch.device("cuda:0"))

    def test_one_visible_gpu_is_cuda_0(self):
        self.assertEqual(self.choose([10, 50, 5], "1", 1), torch.device("cuda:0"))

    def test_uuids_fall_back_to_cuda_0(self):
        self.assertEqual(self.choose([10, 50, 5], "GPU-1234", 1), torch.device("cuda:0"))


if __name__ == "__main__":
    unittest.main()
