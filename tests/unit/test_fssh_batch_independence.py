"""Surface hopping with trajectories that do not depend on the others in their batch."""

import contextlib
import io
import math

import numpy as np
import pytest
import torch

from scripts.tully_surface_hopping.TullyModels import TullyFSSH, TullyModel, TullyMolecule
from seqm.NonadiabaticDynamics import SurfaceHoppingDynamics, _electronic_propagation_kernel, _substep_counts
from seqm.utils.counter_rng import _mix64, _mix_scalar, _signed, counter_uniform

from .test_nonadiabatic_checkpoint_resume import _build_molecule, _seqm_parameters

DT = 0.05


def test_counter_hash_matches_splitmix64():
    assert _mix_scalar(0x9E3779B97F4A7C15) == 0xE220A8397B1DCDAF  # First published output for seed 0.
    values = [0, 1, 2**63 - 1, 2**63, 2**64 - 1]
    values += np.random.default_rng(5).integers(0, 2**63, size=1000).tolist()
    actual = _mix64(torch.tensor([_signed(v) for v in values]))
    assert actual.tolist() == [_signed(_mix_scalar(v)) for v in values]


def test_counter_draws_depend_only_on_seed_id_and_draw_number():
    ids = torch.arange(1000)
    draws = counter_uniform(422, ids, 31)
    order = torch.randperm(1000, generator=torch.Generator().manual_seed(1))
    assert torch.equal(counter_uniform(422, ids[order], 31), draws[order])
    assert torch.equal(counter_uniform(422, ids[123:124], 31), draws[123:124])
    for other in (counter_uniform(423, ids, 31), counter_uniform(422, ids, 32)):
        assert (other != draws).all()


def test_counter_draws_are_uniform_and_uncorrelated():
    stats = pytest.importorskip("scipy.stats")
    ids = torch.arange(100_000)
    draws = counter_uniform(422, ids, 7)
    one_trajectory = torch.cat([counter_uniform(9, torch.tensor([3]), draw) for draw in range(20_000)])
    for sample in (draws, one_trajectory):
        assert 0.0 <= sample.min() and sample.max() < 1.0
        assert stats.kstest(sample.numpy(), "uniform").pvalue > 1e-3
    next_draw, next_seed = counter_uniform(422, ids, 8), counter_uniform(423, ids, 7)
    for a, b in ((draws, next_draw), (draws, next_seed), (draws[:-1], draws[1:])):
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.015  # Five standard errors.


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_largest_counter_draw_is_below_one(monkeypatch, dtype):
    all_bits = torch.tensor([0, -1])
    monkeypatch.setattr("seqm.utils.counter_rng._counter_bits", lambda *args: all_bits)
    assert counter_uniform(0, all_bits, 0, dtype).tolist() == [0.0, 1.0 - torch.finfo(dtype).eps / 2]


def test_substep_counts_follow_each_trajectory():
    # chi = dt * coupling, then min(8 + ceil((chi - 1) / 0.25), 10000) above chi = 1.
    chi = torch.tensor([0.5, 1.0, 1.1, 1.5, 3.0, 100.0, math.inf, math.nan], dtype=torch.float64)
    expected = [8, 8, 9, 10, 16, 404, 10000, 10000]
    coupling = torch.zeros(8, 2, 2, dtype=torch.float64)
    coupling[:, 0, 1] = chi / DT
    zero = torch.zeros_like(coupling)
    assert _substep_counts(coupling, zero, DT).tolist() == expected
    assert _substep_counts(zero, -coupling, DT).tolist() == expected
    # The change over the step counts too: 0.8 to -0.8 is a jump of 1.6.
    assert _substep_counts(coupling[:1] * 1.6, coupling[:1] * -1.6, DT).tolist() == [11]
    live = torch.arange(8) != 5
    assert _substep_counts(coupling, zero, DT, live).tolist() == [8, 8, 9, 10, 16, 8, 10000, 10000]


def test_batched_propagation_matches_one_trajectory_at_a_time():
    g = torch.Generator().manual_seed(1)

    def random(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    counts = torch.tensor([8, 80, 13, 9])
    amp, e0, e1 = random(4, 3, 3), random(4, 3), random(4, 3)
    nd_old, nd_new = (a - a.transpose(1, 2) for a in (10 * random(4, 3, 3), 10 * random(4, 3, 3)))
    args = (amp, e0, e1, nd_old, nd_new)
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    out, hop = _electronic_propagation_kernel(*args, eye, DT, 80, counts)
    for i, count in enumerate(counts.tolist()):
        row = (a[i : i + 1] for a in args)
        expected_out, expected_hop = _electronic_propagation_kernel(*row, eye, DT, count)
        torch.testing.assert_close(out[i : i + 1], expected_out, rtol=0, atol=1e-11)
        torch.testing.assert_close(hop[i : i + 1], expected_hop, rtol=0, atol=1e-11)


VELOCITIES = (0.11, 0.18, 0.26, 0.40, 0.55, 0.75)


def _sharp_crossing(x):
    """Tully's first model with weak coupling, so the coupling spikes at the crossing."""
    a, b, c, d = 0.27211386246, 3.02356179940, 0.0027211386246, 3.57106482609
    decay = torch.exp(-b * x.abs())
    v11, dv11 = a * (1.0 - decay) * torch.sign(x), a * b * decay
    v12 = c * torch.exp(-d * x * x)
    return TullyModel._two_state_from_diabatic(v11, -v11, v12, dv11, -dv11, -2.0 * d * x * v12)


def _run_tully(ids, batch_independent=True):
    dyn = TullyFSSH(
        TullyModel(_sharp_crossing, name="sharp"),
        timestep=0.25,
        nonadiabatic={"batch_independent": batch_independent},
        trajectory_ids=ids if batch_independent else None,
    )
    velocities = torch.tensor([VELOCITIES[i] for i in ids], dtype=torch.float64)
    # Every trajectory reaches the crossing after 12 fs.
    molecule = TullyMolecule(x0=-12.0 * velocities, v0=velocities, mass=1.0971598, dtype=torch.float64)
    with contextlib.redirect_stdout(io.StringIO()):
        dyn.run(molecule, steps=200, reuse_P=True, remove_com=None, seed=11)
    results = {}
    for row, i in enumerate(ids):
        hops = [(e.step, e.from_state, e.to_state, e.accepted) for e in dyn.hop_log if e.mol_index == row]
        final = torch.cat((dyn.populations[row], molecule.coordinates[row, 0], molecule.velocities[row, 0]))
        results[i] = hops, final
    return results


def test_trajectories_do_not_depend_on_their_batch():
    ids = [4, 1, 5, 0, 3, 2]
    batched = _run_tully(ids)
    assert any(hops for hops, _ in batched.values())
    alone = {i: _run_tully([i])[i] for i in ids}
    for i in ids:
        assert batched[i][0] == alone[i][0]
        torch.testing.assert_close(batched[i][1], alone[i][1], rtol=0, atol=1e-10)


@pytest.mark.parametrize("batch_independent", [True, False])
def test_other_trajectories_change_the_substeps_only_by_default(monkeypatch, batch_independent):
    monkeypatch.setattr(TullyFSSH, "_attempt_hop", lambda self: torch.full_like(self._active_states, -1))
    # Trajectory 5 is faster, so its coupling is larger and it needs more substeps than trajectory 4.
    alone = _run_tully([4], batch_independent)[4][1]
    batched = _run_tully([4, 5], batch_independent)[4][1]
    difference = (batched - alone).abs().max()
    assert difference < 1e-12 if batch_independent else difference > 1e-9


@pytest.mark.parametrize("changed", ["orbitals", "states"])
def test_only_trajectories_with_an_unreliable_overlap_use_the_fallback(
    monkeypatch, device, methanal_batch_data, changed
):
    species, coordinates = methanal_batch_data
    fallback = torch.tensor([[0.0, 7.0], [-7.0, 0.0]], dtype=torch.float64, device=device).repeat(3, 1, 1)
    monkeypatch.setattr("seqm.NonadiabaticDynamics.compute_tdc_hamiltonian_fd", lambda *a, **k: fallback)
    original = SurfaceHoppingDynamics._time_derivative_coupling

    overlap = {}  # Each solve can give a state the other sign, so compare within one run.

    def coupling(unreliable, **options):
        keep = 1.0 - torch.tensor(unreliable, dtype=torch.float64, device=device)[:, None, None]

        def without_previous(self, molecule, coords, orbitals, amplitudes, *args):
            if changed == "orbitals":
                orbitals = orbitals * keep
            else:
                amplitudes = amplitudes * keep
            overlap["coupling"], failed = original(self, molecule, coords, orbitals, amplitudes, *args)
            return overlap["coupling"], failed

        monkeypatch.setattr(SurfaceHoppingDynamics, "_time_derivative_coupling", without_previous)
        parameters = _seqm_parameters("AM1", excited=True)
        parameters["nonadiabatic"] = options
        molecule = _build_molecule(device, species.clone(), coordinates.clone(), parameters)
        dyn = SurfaceHoppingDynamics(
            seqm_parameters=parameters,
            timestep=0.1,
            Temp=300.0,
            output={"molid": [], "prefix": "unused", "print every": 0, "checkpoint every": 0},
            initial_state=1,
        ).to(device)
        dyn.run(molecule, steps=1, reuse_P=True, remove_com=None, seed=0)
        return dyn._cache_old["nac_dot"]

    own = coupling([0, 1, 0], batch_independent=True)
    assert ((overlap["coupling"] - fallback).abs().amax(dim=(1, 2)) > 1.0).all()
    torch.testing.assert_close(own[1], fallback[1], rtol=0, atol=0)
    torch.testing.assert_close(own[[0, 2]], overlap["coupling"][[0, 2]], rtol=0, atol=0)
    # By default one unreliable overlap switches the whole batch.
    torch.testing.assert_close(coupling([0, 1, 0]), fallback, rtol=0, atol=0)


@pytest.mark.parametrize("seed", [0.5, True])
def test_a_hop_seed_must_be_an_integer(seed):
    options = {"batch_independent": True, "hop_rng_seed": seed}
    with pytest.raises(ValueError, match="nonadiabatic.hop_rng_seed"):
        TullyFSSH(TullyModel.single_crossing(), nonadiabatic=options)


@pytest.mark.parametrize("ids", [[12, 12], [1.5, 2.0], [[1, 2]], [True, False]])
def test_invalid_trajectory_ids_are_refused(ids):
    options = {"batch_independent": True}
    with pytest.raises(ValueError, match="trajectory_ids must be"):
        TullyFSSH(TullyModel.single_crossing(), nonadiabatic=options, trajectory_ids=ids)


@pytest.mark.parametrize("options, ids", [({"hop_rng_seed": 3}, None), ({}, [4])])
def test_a_hop_seed_or_ids_without_batch_independence_are_refused(options, ids):
    with pytest.raises(ValueError, match="need nonadiabatic.batch_independent=True"):
        TullyFSSH(TullyModel.single_crossing(), nonadiabatic=options, trajectory_ids=ids)


def test_batch_independence_needs_a_seed_and_one_id_per_trajectory():
    options = {"batch_independent": True}
    dyn = TullyFSSH(TullyModel.single_crossing(), nonadiabatic=options, trajectory_ids=[3, 4])
    with pytest.raises(ValueError, match="needs nonadiabatic.hop_rng_seed or run"):
        dyn.run(TullyMolecule(-1.0, 0.1), steps=1)
    with pytest.raises(ValueError, match="2 entries for 1 trajectories"):
        dyn.run(TullyMolecule(-1.0, 0.1), steps=1, seed=0)


@pytest.mark.parametrize(
    "hop_seed, expected",
    [
        (None, [(5, 0), (5, 1), (5, 2), (5, 3), (6, 0), (6, 1)]),
        (17, [(17, 0), (17, 1), (17, 2), (17, 3), (17, 4), (17, 5)]),
    ],
)
def test_hop_draws_repeat_only_with_a_new_run_seed(monkeypatch, hop_seed, expected):
    draws = []

    def record_draw(seed, trajectory_ids, draw, dtype):
        draws.append((seed, draw))
        return counter_uniform(seed, trajectory_ids, draw, dtype)

    monkeypatch.setattr("seqm.NonadiabaticDynamics.counter_uniform", record_draw)
    options = {"batch_independent": True, "hop_rng_seed": hop_seed}
    dyn = TullyFSSH(TullyModel.single_crossing(), nonadiabatic=options)
    molecule = TullyMolecule(-1.0, 0.1)
    with contextlib.redirect_stdout(io.StringIO()):
        for seed in (5, None, 6):
            dyn.run(molecule, steps=2, seed=seed)
    assert draws == expected
