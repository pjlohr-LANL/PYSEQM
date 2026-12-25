"""Random numbers for surface hopping that do not depend on the batch.

Each draw is a function of ``(seed, trajectory ID, step)`` only, so a trajectory
gets the same number at a given step whatever the batch size, order or other
trajectories. The hash nests the splitmix64 finalizer (Steele, Lea & Flood,
OOPSLA 2014) over the three values, using wrapping ``int64`` tensor arithmetic
on the device.
"""

import math

import torch

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB


def _signed(value: int) -> int:
    """The int64 with the same 64 bits as ``value``."""
    value &= _MASK64
    return value - (1 << 64) if value >= (1 << 63) else value


def _shr(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 values (``>>`` on int64 is arithmetic)."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix64(z: torch.Tensor) -> torch.Tensor:
    z = (z ^ _shr(z, 30)) * _signed(_MIX1)
    z = (z ^ _shr(z, 27)) * _signed(_MIX2)
    return z ^ _shr(z, 31)


def _mix_scalar(z: int) -> int:
    """``_mix64`` for one Python integer."""
    z &= _MASK64
    z = ((z ^ (z >> 30)) * _MIX1) & _MASK64
    z = ((z ^ (z >> 27)) * _MIX2) & _MASK64
    return z ^ (z >> 31)


def _counter_bits(seed: int, trajectory_ids: torch.Tensor, step: int) -> torch.Tensor:
    """64 hashed bits, as int64, for each trajectory ID."""
    key = _mix_scalar(_mix_scalar(int(seed) + _GAMMA))
    hashed = _mix64((trajectory_ids.to(torch.int64) + 1) * _signed(_GAMMA) ^ _signed(key))
    return _mix64(hashed ^ _signed(_mix_scalar((int(step) + 1) * _GAMMA)))


def counter_uniform(
    seed: int, trajectory_ids: torch.Tensor, step: int, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """One uniform draw on [0, 1) for each trajectory ID."""
    # Use as many bits as the dtype can hold. Rounding a 53-bit draw to FP32 could give 1.0.
    precision = 1 - int(math.log2(torch.finfo(dtype).eps))
    return _shr(_counter_bits(seed, trajectory_ids, step), 64 - precision).to(dtype).mul_(2.0**-precision)
