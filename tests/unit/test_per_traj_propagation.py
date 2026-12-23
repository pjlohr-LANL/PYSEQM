import contextlib
import io
import math

import pytest
import torch

from scripts.tully_surface_hopping import TullyModels as tully
from seqm.NonadiabaticDynamics import (
    HBAR_EV_FS,
    _electronic_propagation_kernel,
    _electronic_propagation_masked,
    _per_trajectory_substeps,
)

DT = 0.05


def _inputs(nmol, nstates=3, chi=None, seed=0):
    """Random normalized amplitudes, energies and antisymmetric NAC-dot matrices.

    ``chi`` sets dt*max|tau| per row so the adaptive rule spans 8..80 substeps.
    """
    g = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    x = torch.randn(nmol, nstates, generator=g, dtype=dtype)
    y = torch.randn(nmol, nstates, generator=g, dtype=dtype)
    norm = torch.sqrt((x * x + y * y).sum(1, keepdim=True))
    th = (torch.rand(nmol, nstates, generator=g, dtype=dtype) * 2 - 1) * math.pi
    amp = torch.stack((x / norm, y / norm, th), dim=-1)
    e0 = 2.0 + 0.6 * torch.rand(nmol, nstates, generator=g, dtype=dtype)
    e1 = e0 + 0.05 * torch.randn(nmol, nstates, generator=g, dtype=dtype)

    def antisym():
        a = torch.randn(nmol, nstates, nstates, generator=g, dtype=dtype)
        a = a - a.transpose(1, 2)
        return a / a.abs().amax(dim=(1, 2), keepdim=True)

    if chi is None:
        chi = 0.1 + 20.0 * torch.rand(nmol, generator=g, dtype=dtype)
    scale = (chi / DT)[:, None, None]
    nd_old = antisym() * scale
    nd_new = nd_old + 0.3 * antisym() * scale
    return amp, e0, e1, nd_old, nd_new


def _u(amp):
    x, y, th = amp.unbind(-1)
    return torch.stack((x * torch.cos(th) - y * torch.sin(th), x * torch.sin(th) + y * torch.cos(th)), -1)


def _batch_rule(nd_old, nd_new, dt):
    """The original batch-wide rule from _propagate_electronic."""
    dmax = torch.maximum(torch.abs(nd_old), torch.abs(nd_new)).amax()
    djump = torch.abs(nd_new - nd_old).amax()
    chi = dt * torch.maximum(dmax, djump)
    extra = torch.ceil(torch.clamp((chi - 1.0) / 0.25, min=0.0))
    return min(8 + int(extra.to(torch.int64).item()), 80)


def test_substep_rule_matches_batch_rule_on_each_row():
    _, _, _, nd_old, nd_new = _inputs(64)
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    expected = [_batch_rule(nd_old[m : m + 1], nd_new[m : m + 1], DT) for m in range(64)]
    assert nsub.tolist() == expected
    assert min(expected) == 8 and max(expected) == 80
    live = torch.zeros(64, dtype=torch.bool)
    live[::2] = True
    masked = _per_trajectory_substeps(nd_old, nd_new, DT, live)
    assert (masked[~live] == 8).all() and torch.equal(masked[live], nsub[live])


def test_masked_propagator_matches_oracle_row_by_row():
    amp, e0, e1, nd_old, nd_new = _inputs(48, seed=1)
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    out, hop = _electronic_propagation_masked(amp, e0, e1, nd_old, nd_new, eye, DT, nsub, int(nsub.max()))
    for m in range(amp.shape[0]):
        sl = slice(m, m + 1)
        ref, ref_hop = _electronic_propagation_kernel(
            amp[sl], e0[sl], e1[sl], nd_old[sl], nd_new[sl], eye, DT, int(nsub[m])
        )
        torch.testing.assert_close(_u(out[sl]), _u(ref), rtol=0, atol=1e-12)
        torch.testing.assert_close(hop[sl], ref_hop, rtol=0, atol=1e-12)


def test_masked_propagator_equals_original_kernel_when_all_rows_use_base_count():
    amp, e0, e1, nd_old, nd_new = _inputs(32, chi=torch.full((32,), 0.5, dtype=torch.float64), seed=2)
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    assert (nsub == 8).all()
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    out, hop = _electronic_propagation_masked(amp, e0, e1, nd_old, nd_new, eye, DT, nsub, 8)
    ref, ref_hop = _electronic_propagation_kernel(amp, e0, e1, nd_old, nd_new, eye, DT, 8)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-14)
    torch.testing.assert_close(hop, ref_hop, rtol=0, atol=1e-14)


def test_masked_propagator_rows_do_not_depend_on_batch_membership():
    amp, e0, e1, nd_old, nd_new = _inputs(40, seed=3)
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    full, full_hop = _electronic_propagation_masked(
        amp, e0, e1, nd_old, nd_new, eye, DT, nsub, int(nsub.max())
    )
    sub = torch.tensor([5, 17, 2, 33])
    part, part_hop = _electronic_propagation_masked(
        amp[sub], e0[sub], e1[sub], nd_old[sub], nd_new[sub], eye, DT, nsub[sub], int(nsub[sub].max())
    )
    torch.testing.assert_close(_u(part), _u(full[sub]), rtol=0, atol=1e-13)
    torch.testing.assert_close(part_hop, full_hop[sub], rtol=0, atol=1e-13)


def test_tight_substep_rule_bounds_the_step_and_cuts_the_norm_error():
    amp, e0, e1, nd_old, nd_new = _inputs(
        32, chi=torch.linspace(0.05, 130.0, 32, dtype=torch.float64), seed=5
    )
    chi = DT * torch.maximum(torch.maximum(nd_old.abs(), nd_new.abs()), (nd_new - nd_old).abs()).amax(
        dim=(1, 2)
    )
    tight = _per_trajectory_substeps(nd_old, nd_new, DT, nmax=100000, eta=0.025, trigger=0.0)
    assert bool((chi / tight <= 0.025 + 1e-12).all())
    default = _per_trajectory_substeps(nd_old, nd_new, DT)
    assert int(default.max()) == 80 and bool((tight >= default).all())
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)

    def norm_err(nsub):
        out, _ = _electronic_propagation_masked(amp, e0, e1, nd_old, nd_new, eye, DT, nsub, int(nsub.max()))
        return ((out[..., 0] ** 2 + out[..., 1] ** 2).sum(1) - 1).abs()

    assert float(norm_err(tight).max()) < 1e-6 < float(norm_err(default).max())


def test_masked_propagator_norm_error_matches_oracle():
    """RK4 is not unitary; the masked path must reproduce the oracle's norm error, not remove it."""
    amp, e0, e1, nd_old, nd_new = _inputs(16, seed=4)
    nsub = _per_trajectory_substeps(nd_old, nd_new, DT)
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    out, _ = _electronic_propagation_masked(amp, e0, e1, nd_old, nd_new, eye, DT, nsub, int(nsub.max()))
    norm = (out[..., 0] ** 2 + out[..., 1] ** 2).sum(1)
    for m in range(16):
        sl = slice(m, m + 1)
        ref, _ = _electronic_propagation_kernel(
            amp[sl], e0[sl], e1[sl], nd_old[sl], nd_new[sl], eye, DT, int(nsub[m])
        )
        ref_norm = (ref[..., 0] ** 2 + ref[..., 1] ** 2).sum(1)
        torch.testing.assert_close(norm[sl], ref_norm, rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------
# Engine level: Tully FSSH with a sharp avoided crossing.
# ---------------------------------------------------------------------------


def _sharp_crossing():
    A, B, C, D = 0.27211386246, 3.02356179940, 0.13605693123 * 0.02, 3.57106482609

    def pot(x):
        absx = torch.abs(x)
        exp_abs = torch.exp(-B * absx)
        V11 = A * (1.0 - exp_abs) * torch.sign(x)
        dV11 = A * B * exp_abs
        V12 = C * torch.exp(-D * x * x)
        dV12 = -2.0 * D * x * V12
        return tully.TullyModel._two_state_from_diabatic(V11, -V11, V12, dV11, -dV11, dV12)

    return tully.TullyModel(pot, name="sharp")


V0 = (0.11, 0.18, 0.26, 0.40, 0.55, 0.75)


T_CROSS = 12.0  # fs; every row reaches the crossing together, as in a large batch


def _run_tully(ids, *, substep_mode, steps=200, dt=0.25, **rule):
    na = {
        "substep_mode": substep_mode,
        "propagator": "torch",
        "hop_rng": "counter",
        "hop_rng_seed": 11,
        "record_substep_demand": True,
        **rule,
    }
    dyn = tully.TullyFSSH(_sharp_crossing(), timestep=dt, nonadiabatic=na)
    dyn.trajectory_ids = torch.tensor(ids)
    v0 = torch.tensor([V0[i] for i in ids], dtype=torch.double)
    mol = tully.TullyMolecule(x0=-T_CROSS * v0, v0=v0, mass=1.0971598, dtype=torch.double)
    with contextlib.redirect_stdout(io.StringIO()):
        dyn.run(mol, steps=steps, reuse_P=True, remove_com=None, seed=99)
    hops = sorted((int(ids[e.mol_index]), e.step, e.from_state, e.to_state, e.accepted) for e in dyn.hop_log)
    return dict(
        x=mol.coordinates[:, 0, 0].clone(),
        v=mol.velocities[:, 0, 0].clone(),
        state=dyn._active_states.clone(),
        u=_u(dyn._amp_phase.clone()),
        hops=hops,
        demand=dyn.substep_histogram,
        batch=dyn.substep_batch_counts,
    )


def _split(result, ids):
    return {
        i: {
            k: (v[pos] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == len(ids) else v)
            for k, v in result.items()
        }
        for pos, i in enumerate(ids)
    }


def test_per_trajectory_engine_is_batch_invariant():
    ids = list(range(len(V0)))
    batched = _run_tully(ids, substep_mode="per_trajectory")
    demand = {n: int(c) for n, c in enumerate(batched["demand"].tolist()) if c}
    assert max(demand) > 8 and demand.get(8, 0) > 0, demand  # adaptive substeps really vary by row
    assert len(batched["hops"]) > 0
    rows = _split(batched, ids)
    for i in ids:
        alone = _run_tully([i], substep_mode="per_trajectory")
        assert [h for h in batched["hops"] if h[0] == i] == alone["hops"]
        assert int(rows[i]["state"]) == int(alone["state"][0])
        torch.testing.assert_close(rows[i]["x"], alone["x"][0], rtol=0, atol=1e-10)
        torch.testing.assert_close(rows[i]["v"], alone["v"][0], rtol=0, atol=1e-12)
        torch.testing.assert_close(rows[i]["u"], alone["u"][0], rtol=0, atol=1e-10)


def test_batch_max_engine_couples_trajectories_through_the_substep_count():
    """Characterization of the original rule: one row's spike changes another row's integration."""
    ids = list(range(len(V0)))
    batched = _run_tully(ids, substep_mode="batch_max")
    rows = _split(batched, ids)
    worst = 0.0
    for i in ids:
        alone = _run_tully([i], substep_mode="batch_max")
        worst = max(worst, float((rows[i]["u"] - alone["u"][0]).abs().max()))
    assert worst > 1e-9


def test_engine_uses_the_configured_substep_rule():
    ids = list(range(len(V0)))
    rule = dict(substep_eta=0.05, substep_trigger=0.0, substep_max=4096)
    tight = _run_tully(ids, substep_mode="per_trajectory", **rule)
    loose = _run_tully(ids, substep_mode="per_trajectory")
    demand = [n for n, c in enumerate(tight["demand"].tolist()) if c]
    assert max(demand) > max(n for n, c in enumerate(loose["demand"].tolist()) if c)
    batch = _run_tully(ids, substep_mode="batch_max", **rule)
    assert max(batch["batch"]) == max(demand)  # batch-wide max of the same rule

    def norm(r):
        return float(((r["u"] ** 2).sum((1, 2)) - 1).abs().max())

    assert norm(tight) < norm(loose)


@pytest.mark.parametrize("mode", ["batch_max", "per_trajectory"])
def test_adaptive_counts_ignore_inactive_rows(mode):
    options = {"substep_mode": mode, "propagator": "torch", "record_substep_demand": True}
    dyn = tully.TullyFSSH(tully.TullyModel.single_crossing(), timestep=DT, nonadiabatic=options)
    dyn._termination_enabled = dyn._has_terminated = True
    dyn._live_mask_cache = torch.tensor([True, True, False])
    chi = torch.tensor([0.1, 1.5, 50.0], dtype=torch.float64)
    amp, e0, e1, nd, _ = _inputs(3, nstates=2, chi=chi)
    dyn._amp_phase = amp.clone()
    dyn._propagate_electronic({"energies": e0, "nac_dot": nd}, {"energies": e1, "nac_dot": nd})
    assert torch.equal(dyn._amp_phase[2], amp[2])
    assert torch.count_nonzero(dyn._hop_integral[2]) == 0
    assert dyn.substep_histogram.sum() == 2
    assert dyn.substep_histogram[8] == dyn.substep_histogram[10] == 1
    assert dyn.substep_batch_counts == ({10: 1} if mode == "batch_max" else {})


def test_constant_two_state_coupling_matches_analytic_population():
    # A fixed 1 eV gap and an antisymmetric, constant time-derivative coupling.
    tau = 5.0
    gap = 1.0
    omega = math.hypot(tau, gap / (2 * HBAR_EV_FS))
    expected = (tau * math.sin(omega * DT) / omega) ** 2
    cfg = {"substep_mode": "per_trajectory", "substep_base": 64, "propagator": "auto"}
    dyn = tully.TullyFSSH(tully.TullyModel.single_crossing(), timestep=DT, nonadiabatic=cfg)
    dyn._amp_phase = torch.zeros((1, 2, 3), dtype=torch.float64)
    dyn._amp_phase[0, 0, 0] = 1.0
    cache = {
        "energies": torch.tensor([[0.0, gap]], dtype=torch.float64),
        "nac_dot": torch.tensor([[[0.0, tau], [-tau, 0.0]]], dtype=torch.float64),
    }
    dyn._propagate_electronic(cache, cache)
    assert dyn.populations[0, 1].item() == pytest.approx(expected, abs=1e-12)
    assert dyn.populations.sum().item() == pytest.approx(1.0, abs=1e-12)
    assert dyn.substep_histogram is None


@pytest.mark.parametrize(
    "key, value",
    [
        ("substep_mode", "unknown"),
        ("propagator", "unknown"),
        ("hop_rng", "unknown"),
        ("substep_base", 0),
        ("substep_base", 3.5),
        ("substep_max", 7),
        ("substep_eta", 0.0),
        ("substep_eta", math.inf),
        ("substep_trigger", math.nan),
        ("substep_trigger", -0.1),
        ("propagator", "triton"),
        ("hop_rng_seed", 0.25),
    ],
)
def test_invalid_engine_setting(key, value):
    with pytest.raises(ValueError, match=key):
        tully.TullyFSSH(tully.TullyModel.single_crossing(), nonadiabatic={key: value})


@pytest.mark.parametrize("hop_seed", [None, 17])
def test_counter_seed_on_repeated_runs(hop_seed):
    options = {"hop_rng": "counter", "hop_rng_seed": hop_seed}
    dyn = tully.TullyFSSH(tully.TullyModel.single_crossing(), nonadiabatic=options)
    if hop_seed is None:
        with pytest.raises(ValueError, match="hop_rng_seed"):
            dyn.run(tully.TullyMolecule(-1.0, 0.1), steps=1)
    for seed in (0, 23):
        dyn.run(tully.TullyMolecule(-1.0, 0.1), steps=1, seed=seed)
        assert dyn._hop_rng_seed == (seed if hop_seed is None else hop_seed)


def test_explicit_triton_request_fails_on_unsupported_device(monkeypatch):
    monkeypatch.setattr("seqm.NonadiabaticDynamics.triton_propagation_supported", lambda amp: False)
    options = {"substep_mode": "per_trajectory", "propagator": "triton"}
    dyn = tully.TullyFSSH(tully.TullyModel.single_crossing(), nonadiabatic=options)
    amp, e0, e1, nd_old, nd_new = _inputs(2, nstates=2)
    dyn._amp_phase = amp
    with pytest.raises(RuntimeError, match="Triton"):
        dyn._propagate_electronic({"energies": e0, "nac_dot": nd_old}, {"energies": e1, "nac_dot": nd_new})


@pytest.mark.parametrize("field", ["e0", "e1", "nd_old", "nd_new", "nsub"])
def test_triton_rejects_mismatched_batch_before_launch(monkeypatch, field):
    from seqm.utils import propagation_triton

    # Only the host-side shape checks run here, including on CPU-only CI.
    monkeypatch.setattr(propagation_triton, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(propagation_triton, "_interpreting", lambda: True)
    names = ("amp", "e0", "e1", "nd_old", "nd_new")
    inputs = dict(zip(names, _inputs(2)))
    inputs["nsub"] = torch.tensor([8, 17])
    inputs[field] = inputs[field][:1]
    with pytest.raises(ValueError, match=field):
        propagation_triton.propagate_per_trajectory_triton(**inputs, dt_total=DT, hbar_ev_fs=HBAR_EV_FS)
