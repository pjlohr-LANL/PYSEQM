"""Triton FSSH electronic propagator with a substep count per trajectory.

This kernel performs the same arithmetic as
``seqm.NonadiabaticDynamics._electronic_propagation_kernel`` for every row, but
each trajectory loops over its own number of RK4 substeps. One program handles
``BLOCK`` trajectories. The loop runs to the block maximum and masks the update
for rows that have finished. Rows never interact, so a trajectory's result does
not depend on the other rows in the batch.

Each trajectory holds its few electronic states and coupling matrices in
registers. One launch replaces the eager loop of roughly 100 kernels per
substep. The count can differ per row without any host synchronization.
"""

import math

import torch

try:  # pragma: no cover - exercised only where Triton is installed
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False

MAX_STATES = 8
_CONSTS = {}


def _constants(dt_total: float, hbar_ev_fs: float, device) -> torch.Tensor:
    key = (float(dt_total), float(hbar_ev_fs), str(device))
    value = _CONSTS.get(key)
    if value is None:
        value = torch.tensor(
            [float(dt_total), float(hbar_ev_fs), math.pi, 2.0 * math.pi], dtype=torch.float64, device=device
        )
        _CONSTS[key] = value
    return value


if TRITON_AVAILABLE:

    @triton.jit
    def _rhs(x, y, th, nd):
        # u = (x + i y) exp(i th);  r = nd @ u;  returns (dx, dy) as in _electronic_rhs.
        ct = tl.cos(th)
        st = tl.sin(th)
        u_re = x * ct - y * st
        u_im = x * st + y * ct
        r_re = tl.sum(nd * u_re[:, None, :], axis=2)
        r_im = tl.sum(nd * u_im[:, None, :], axis=2)
        dx = -(ct * r_re + st * r_im)
        dy = st * r_re - ct * r_im
        return dx, dy

    @triton.jit
    def _fssh_rk4_kernel(
        amp_ptr,
        e0_ptr,
        e1_ptr,
        ndo_ptr,
        ndn_ptr,
        nsub_ptr,
        out_amp_ptr,
        hop_ptr,
        consts_ptr,
        nmol,
        S: tl.constexpr,
        SP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # FP64 scalars come from memory: Triton would type Python floats as FP32.
        dt_total = tl.load(consts_ptr)
        hbar = tl.load(consts_ptr + 1)
        PI = tl.load(consts_ptr + 2)
        TWO_PI = tl.load(consts_ptr + 3)

        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        rmask = rows < nmol
        si = tl.arange(0, SP)
        smask = si < S
        vmask = rmask[:, None] & smask[None, :]
        mmask = vmask[:, :, None] & smask[None, None, :]

        aoff = rows[:, None] * (S * 3) + si[None, :] * 3
        x = tl.load(amp_ptr + aoff, mask=vmask, other=0.0)
        y = tl.load(amp_ptr + aoff + 1, mask=vmask, other=0.0)
        th = tl.load(amp_ptr + aoff + 2, mask=vmask, other=0.0)

        eoff = rows[:, None] * S + si[None, :]
        e0 = tl.load(e0_ptr + eoff, mask=vmask, other=0.0)
        e1 = tl.load(e1_ptr + eoff, mask=vmask, other=0.0)

        moff = rows[:, None, None] * (S * S) + si[None, :, None] * S + si[None, None, :]
        nd_old = tl.load(ndo_ptr + moff, mask=mmask, other=0.0)
        nd_new = tl.load(ndn_ptr + moff, mask=mmask, other=0.0)

        nsub = tl.load(nsub_ptr + rows, mask=rmask, other=0)
        inv_nsub = 1.0 / tl.maximum(nsub, 1).to(tl.float64)

        de = e1 - e0
        dnd = nd_new - nd_old
        de_sub = de * inv_nsub[:, None]
        dt_sub = dt_total * inv_nsub
        half_dt_sub = (0.5 * dt_sub)[:, None]
        dt_over_hbar = dt_sub / hbar
        half_dt_over_hbar = (0.5 * dt_over_hbar)[:, None]
        one_sixth_dt = (dt_sub / 6.0)[:, None]
        dt_sub_v = dt_sub[:, None]
        dt_over_hbar_v = dt_over_hbar[:, None]

        smax = tl.max(nsub, axis=0)
        for s in range(0, smax):
            active = (s < nsub)[:, None]
            tau = s * inv_nsub
            tau_half = tau + 0.5 * inv_nsub
            tau_full = tau + inv_nsub

            e1s = e0 + tau[:, None] * de
            e2s = e0 + tau_half[:, None] * de
            nd1 = nd_old + tau[:, None, None] * dnd
            nd2 = nd_old + tau_half[:, None, None] * dnd
            nd4 = nd_old + tau_full[:, None, None] * dnd

            dx1, dy1 = _rhs(x, y, th, nd1)
            x2 = x + half_dt_sub * dx1
            y2 = y + half_dt_sub * dy1
            th2 = th - half_dt_over_hbar * (e1s + 0.25 * de_sub)
            dx2, dy2 = _rhs(x2, y2, th2, nd2)
            x3 = x + half_dt_sub * dx2
            y3 = y + half_dt_sub * dy2
            dx3, dy3 = _rhs(x3, y3, th2, nd2)
            x4 = x + dt_sub_v * dx3
            y4 = y + dt_sub_v * dy3
            th4 = th - dt_over_hbar_v * e2s
            dx4, dy4 = _rhs(x4, y4, th4, nd4)

            x_new = x + one_sixth_dt * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)
            y_new = y + one_sixth_dt * (dy1 + 2.0 * dy2 + 2.0 * dy3 + dy4)
            th_new = th - e2s * dt_over_hbar_v
            x = tl.where(active, x_new, x)
            y = tl.where(active, y_new, y)
            th = tl.where(active, th_new, th)

        # torch.remainder(th + pi, 2 pi) - pi
        t = th + PI
        t = t - TWO_PI * tl.floor(t / TWO_PI)
        th = t - PI

        tl.store(out_amp_ptr + aoff, x, mask=vmask)
        tl.store(out_amp_ptr + aoff + 1, y, mask=vmask)
        tl.store(out_amp_ptr + aoff + 2, th, mask=vmask)

        ct = tl.cos(th)
        st = tl.sin(th)
        u_re = x * ct - y * st
        u_im = x * st + y * ct
        hop = u_re[:, :, None] * u_re[:, None, :] + u_im[:, :, None] * u_im[:, None, :]
        hop = hop * nd_new * (2.0 * dt_total)
        offdiag = si[None, :, None] != si[None, None, :]
        hop = tl.where(offdiag, hop, 0.0)
        tl.store(hop_ptr + moff, hop, mask=mmask)


def triton_propagation_supported(amp: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE
        and amp.dtype == torch.float64
        and amp.dim() == 3
        and 1 <= amp.shape[1] <= MAX_STATES
        and amp.shape[2] == 3
        and (amp.is_cuda or _interpreting())
    )


def _interpreting() -> bool:
    import os

    return os.environ.get("TRITON_INTERPRET", "0") not in ("", "0")


def propagate_per_trajectory_triton(
    amp: torch.Tensor,
    e0: torch.Tensor,
    e1: torch.Tensor,
    nd_old: torch.Tensor,
    nd_new: torch.Tensor,
    dt_total: float,
    nsub: torch.Tensor,
    hbar_ev_fs: float,
):
    """Propagate ``amp`` (nmol, S, 3) with per-row substep counts ``nsub`` (nmol,).

    Returns ``(amp_new, hop_int)`` matching ``_electronic_propagation_kernel``.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not triton_propagation_supported(amp):
        raise ValueError(f"Expected FP64 GPU amplitudes of shape (nmol, S, 3) with 1 <= S <= {MAX_STATES}.")
    nmol, nstates, _ = amp.shape
    # Raw kernel offsets assume these exact layouts. Check metadata without
    # reading device values or synchronizing the stream.
    for name, tensor, shape in (
        ("e0", e0, (nmol, nstates)),
        ("e1", e1, (nmol, nstates)),
        ("nd_old", nd_old, (nmol, nstates, nstates)),
        ("nd_new", nd_new, (nmol, nstates, nstates)),
        ("nsub", nsub, (nmol,)),
    ):
        if tensor.shape != shape or tensor.device != amp.device:
            raise ValueError(f"{name} must have shape {shape} on {amp.device}.")
    if nsub.dtype not in (torch.int32, torch.int64):
        raise ValueError("nsub must contain integer substep counts.")
    amp = amp.contiguous()
    e0 = e0.contiguous()
    e1 = e1.contiguous()
    nd_old = nd_old.contiguous()
    nd_new = nd_new.contiguous()
    nsub = nsub.to(torch.int32).contiguous()
    out_amp = torch.empty_like(amp)
    hop = torch.empty((nmol, nstates, nstates), dtype=amp.dtype, device=amp.device)
    if nmol == 0:
        return out_amp, hop
    sp = max(2, 1 << math.ceil(math.log2(nstates)))
    block = max(1, min(64, 1024 // (sp * sp)))
    grid = (triton.cdiv(nmol, block),)
    _fssh_rk4_kernel[grid](
        amp,
        e0,
        e1,
        nd_old,
        nd_new,
        nsub,
        out_amp,
        hop,
        _constants(dt_total, hbar_ev_fs, amp.device),
        nmol,
        S=nstates,
        SP=sp,
        BLOCK=block,
        num_warps=4,
    )
    return out_amp, hop
