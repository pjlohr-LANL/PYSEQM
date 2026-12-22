"""Counter-based uniform random numbers for batch-invariant surface hopping.

Each draw is a pure function of ``(seed, trajectory_id, step, stream)``. A
trajectory therefore receives the same random number at a given step whatever
the batch size, the batch order or the other trajectories present. A restart
needs only the seed and the step counter.

The hash nests the splitmix64 finalizer (Steele, Lea & Flood, OOPSLA 2014)
over the counter words. All arithmetic uses wrapping ``int64`` tensor
operations on the device, so a draw for N trajectories costs a few kernels
instead of N generator calls.
"""

from typing import Union

import torch

_MASK64 = (1 << 64) - 1


def _signed(value: int) -> int:
    value &= _MASK64
    return value - (1 << 64) if value >= (1 << 63) else value


_GAMMA = _signed(0x9E3779B97F4A7C15)
_MIX1 = _signed(0xBF58476D1CE4E5B9)
_MIX2 = _signed(0x94D049BB133111EB)
_STREAM = _signed(0xD1B54A32D192ED03)
_MANTISSA = (1 << 53) - 1
_INV_2_53 = 1.0 / float(1 << 53)


def _shr(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift of int64 values (``>>`` on int64 is arithmetic)."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix64(z: torch.Tensor) -> torch.Tensor:
    z = (z ^ _shr(z, 30)) * _MIX1
    z = (z ^ _shr(z, 27)) * _MIX2
    return z ^ _shr(z, 31)


def _mix_scalar(z: int) -> int:
    """Python-int reference of ``_mix64`` used to fold scalar counter words."""
    z &= _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def counter_bits(
    seed: int,
    trajectory_ids: torch.Tensor,
    step: Union[int, torch.Tensor],
    stream: int = 0,
) -> torch.Tensor:
    """Return 64 hashed bits (as int64) for each trajectory id."""
    if trajectory_ids.dtype != torch.int64:
        trajectory_ids = trajectory_ids.to(torch.int64)
    key = _mix_scalar(_mix_scalar(int(seed) + 0x9E3779B97F4A7C15) ^ ((int(stream) * 0xD1B54A32D192ED03) & _MASK64))
    h = _mix64((trajectory_ids + 1) * _GAMMA ^ _signed(key))
    if torch.is_tensor(step):
        step_word = _mix64((step.to(device=h.device, dtype=torch.int64) + 1) * _GAMMA)
    else:
        step_word = _signed(_mix_scalar(((int(step) + 1) * 0x9E3779B97F4A7C15) & _MASK64))
    return _mix64(h ^ step_word)


def counter_uniform(
    seed: int,
    trajectory_ids: torch.Tensor,
    step: Union[int, torch.Tensor],
    stream: int = 0,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Uniform draws on [0, 1) with 53 random bits, one per trajectory id."""
    bits = counter_bits(seed, trajectory_ids, step, stream)
    return (_shr(bits, 11) & _MANTISSA).to(torch.float64).mul_(_INV_2_53).to(dtype)
