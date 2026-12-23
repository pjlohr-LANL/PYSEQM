"""Triton per-trajectory propagator vs the eager oracle.

Runs on CUDA, or on CPU with ``TRITON_INTERPRET=1`` set before Python starts.
"""

import os

import pytest
import torch

from seqm.NonadiabaticDynamics import HBAR_EV_FS, _electronic_propagation_kernel, _per_trajectory_substeps
from seqm.utils.propagation_triton import TRITON_AVAILABLE, propagate_per_trajectory_triton

from .test_per_traj_propagation import DT, _inputs, _u

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") not in ("", "0")
if not TRITON_AVAILABLE or not (torch.cuda.is_available() or INTERPRET):
    pytest.skip("needs Triton on CUDA or TRITON_INTERPRET=1", allow_module_level=True)

DEVICE = "cuda" if torch.cuda.is_available() and not INTERPRET else "cpu"
SIZES = (1, 7, 64) if INTERPRET else (1, 7, 1024)


@pytest.mark.parametrize("nmol", SIZES)
@pytest.mark.parametrize("nstates", (2, 3, 5))
def test_triton_matches_oracle_row_by_row(nmol, nstates):
    amp, e0, e1, nd_old, nd_new = (t.to(DEVICE) for t in _inputs(nmol, nstates=nstates, seed=nmol + nstates))
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    out, hop = propagate_per_trajectory_triton(amp, e0, e1, nd_old, nd_new, DT, nsub, HBAR_EV_FS)
    eye = torch.eye(nstates, dtype=torch.float64, device=DEVICE).unsqueeze(0)
    rows = range(nmol) if nmol <= 64 else range(0, nmol, 37)
    for m in rows:
        sl = slice(m, m + 1)
        ref, ref_hop = _electronic_propagation_kernel(
            amp[sl], e0[sl], e1[sl], nd_old[sl], nd_new[sl], eye, DT, int(nsub[m])
        )
        torch.testing.assert_close(_u(out[sl]), _u(ref), rtol=0, atol=1e-12)
        torch.testing.assert_close(hop[sl], ref_hop, rtol=0, atol=1e-12)


@pytest.mark.parametrize("nstates, block", [(3, 64), (8, 16)])
def test_triton_mixed_substeps_above_legacy_cap(nstates, block):
    # Straddle the block boundary with two different maxima and leave a short row in each block.
    counts = [8] * (block - 1) + [81, 97, 8]
    nsub = torch.tensor(counts, device=DEVICE)
    chi = torch.full((len(counts),), 0.5, dtype=torch.float64)
    chi[block - 1 : block + 1] = 2.0
    inputs = tuple(t.to(DEVICE) for t in _inputs(len(counts), nstates=nstates, chi=chi, seed=9))
    out, hop = propagate_per_trajectory_triton(*inputs, DT, nsub, HBAR_EV_FS)
    eye = torch.eye(nstates, dtype=torch.float64, device=DEVICE).unsqueeze(0)
    # The eager kernel takes one scalar count, so group only the reference calls.
    for count in sorted(set(counts)):
        rows = nsub == count
        ref, ref_hop = _electronic_propagation_kernel(*(t[rows] for t in inputs), eye, DT, count)
        torch.testing.assert_close(_u(out[rows]), _u(ref), rtol=0, atol=1e-12)
        torch.testing.assert_close(hop[rows], ref_hop, rtol=0, atol=1e-12)


def test_triton_rows_are_bitwise_independent_of_the_batch():
    amp, e0, e1, nd_old, nd_new = (t.to(DEVICE) for t in _inputs(130, seed=8))
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    full, full_hop = propagate_per_trajectory_triton(amp, e0, e1, nd_old, nd_new, DT, nsub, HBAR_EV_FS)
    sub = torch.tensor([129, 3, 64, 65, 0], device=DEVICE)
    part, part_hop = propagate_per_trajectory_triton(
        amp[sub], e0[sub], e1[sub], nd_old[sub], nd_new[sub], DT, nsub[sub], HBAR_EV_FS
    )
    assert torch.equal(part, full[sub])
    assert torch.equal(part_hop, full_hop[sub])
