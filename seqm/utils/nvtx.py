"""Optional NVTX ranges for Nsight Systems profiling.

Set ``SEQM_NVTX=1`` before import to emit ranges. Otherwise ``nvtx_range``
returns a shared no-op context manager.
"""

import contextlib
import os

import torch

NVTX_ENABLED = os.environ.get("SEQM_NVTX", "0") not in ("", "0")
_NULL = contextlib.nullcontext()


def nvtx_range(name: str):
    if NVTX_ENABLED and torch.cuda.is_available():
        return torch.cuda.nvtx.range(name)
    return _NULL
