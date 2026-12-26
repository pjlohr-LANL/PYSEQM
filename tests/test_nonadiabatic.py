import math
from types import SimpleNamespace

import pytest
import torch

import seqm.NonadiabaticDynamics as namd_module
from seqm.MolecularDynamics import CONSTANTS
from seqm.Molecule import Molecule
from seqm.NonadiabaticDynamics import NonadiabaticDynamicsBase, SurfaceHoppingDynamics
from seqm.seqm_functions.constants import Constants
from seqm.seqm_functions.scf_loop import build_initial_density


class DummyNAD(NonadiabaticDynamicsBase):
    """Lightweight subclass that bypasses heavy init/ES for unit testing."""

    def __init__(self):
        # Skip parent init
        pass


class DummyFSSH(SurfaceHoppingDynamics):
    """Lightweight surface-hopping subclass for unit testing hop logic."""

    def __init__(self):
        # Let monkeypatch restore attributes without constructing an electronic structure driver.
        torch.nn.Module.__init__(self)


def make_dummy(nstates=2, timestep=1.0, substeps=4):
    nad = DummyNAD()
    nad.timestep = timestep
    nad.damp = None
    nad._electronic_substeps = substeps
    nad._nstates = nstates
    nad._amp_phase = torch.zeros((1, nstates, 3), dtype=torch.float64)
    nad._amp_phase[0, 0, 0] = 1.0
    nad._current_potential = None
    nad._hop_integral = None
    nad._apc_window = 2
    nad._detect_crossings_flag = True
    nad._trivial_crossing_mask = None
    # Minimal state/caches used by internal helpers.
    nad._eye_cache = {}
    nad._arange_cache = {}
    nad._perm_cost_buffers = {}
    nad._trivial_zero_buffers = {}
    nad._trivial_swap_buffers = {}
    nad._hop_buffer = None
    nad._active_states = torch.zeros((1,), dtype=torch.long)
    nad.post_hop_holdoff = torch.zeros((1,), dtype=torch.long)
    nad.prev_state = torch.full((1,), -1, dtype=torch.long)
    nad._termination_enabled = False
    nad._terminated_mask = None
    nad._batch_independent = False
    return nad


def make_dummy_fssh(nmol=1, nstates=2):
    dyn = DummyFSSH()
    dyn.timestep = 1.0
    dyn.damp = None
    dyn._nstates = nstates
    dyn._amp_phase = torch.zeros((nmol, nstates, 3), dtype=torch.float64)
    dyn._amp_phase[:, 0, 0] = 1.0
    dyn._current_potential = None
    dyn._hop_integral = None
    dyn._apc_window = 2
    dyn._detect_crossings_flag = True
    dyn._eye_cache = {}
    dyn._arange_cache = {}
    dyn._perm_cost_buffers = {}
    dyn._trivial_zero_buffers = {}
    dyn._trivial_swap_buffers = {}
    dyn._hop_buffer = None
    dyn._active_states = torch.zeros((nmol,), dtype=torch.long)
    dyn.post_hop_holdoff = torch.zeros((nmol,), dtype=torch.long)
    dyn.prev_state = torch.full((nmol,), -1, dtype=torch.long)
    dyn._decohere_on_hop = True
    dyn._trivial_crossing_mask = None
    dyn.hop_log = []
    return dyn


def make_dummy_molecule(nmol=1, molsize=1, dtype=torch.float64):
    zeros = torch.zeros((nmol, molsize, 3), dtype=dtype)
    return SimpleNamespace(
        coordinates=zeros.clone(),
        velocities=zeros.clone(),
        force=zeros.clone(),
        acc=zeros.clone(),
        mass_inverse=torch.ones((nmol, molsize, 1), dtype=dtype),
        Etot=torch.full((nmol,), 1.2, dtype=dtype),
        dm=torch.ones((nmol, 1, 1), dtype=dtype),
    )


def test_termination_freezes_rows_and_resets_failed_guesses(monkeypatch):
    nad = make_dummy(nstates=2)
    nad._termination_enabled = True
    nad._s0_s1_threshold_ev = 0.2
    nad._terminated_mask = torch.zeros(3, dtype=torch.bool)
    nad._termination_reason = torch.zeros(3, dtype=torch.int8)
    nad._termination_step = torch.full((3,), -1, dtype=torch.long)
    nad._has_terminated = False
    nad.esdriver = SimpleNamespace(notconverged=torch.tensor([False, True, False]))
    molecule = make_dummy_molecule(nmol=3)
    molecule.species = torch.ones((3, 1), dtype=torch.long)
    monkeypatch.setattr(namd_module, "build_initial_density", lambda _, dm: torch.zeros_like(dm))
    coords_before = molecule.coordinates.clone()
    molecule.coordinates.add_(1.0)
    molecule.velocities.add_(2.0)
    molecule.acc.add_(3.0)
    molecule.cis_converged = torch.tensor([True, True, False])

    nad._update_termination(
        molecule,
        torch.tensor([[0.1, 0.4], [0.3, 0.7], [0.3, 0.7]], dtype=torch.float64),
        coords_before,
        step=7,
    )

    assert nad._terminated_mask.tolist() == [True, True, True]
    assert nad._termination_reason.tolist() == [1, 2, 3]
    assert nad._termination_step.tolist() == [7, 7, 7]
    assert torch.allclose(molecule.coordinates[1], coords_before[1])
    assert torch.allclose(molecule.coordinates[2], coords_before[2])
    assert torch.allclose(molecule.dm[1], torch.zeros_like(molecule.dm[1]))
    assert nad._reset_cis_guess
    assert torch.allclose(molecule.velocities, torch.zeros_like(molecule.velocities))
    assert torch.allclose(molecule.acc, torch.zeros_like(molecule.acc))


def test_initial_density_can_replace_the_density_after_a_failed_scf(methanal_batch_data, device):
    species, coordinates = methanal_batch_data
    parameters = {"method": "AM1", "scf_eps": 1.0e-6, "scf_converger": [1]}
    molecule = Molecule(Constants().to(device), parameters, coordinates, species).to(device)
    # Termination passes the full density matrix, the SCF its block form.
    full = torch.ones((3, 16, 16), dtype=torch.float64, device=device)
    blocks = torch.ones((3 * 4 * 4, 4, 4), dtype=torch.float64, device=device)
    density = build_initial_density(molecule, full)
    assert density.shape == full.shape
    assert torch.equal(density, build_initial_density(molecule, blocks))
    # Methanal has 12 valence electrons.
    assert density.diagonal(dim1=1, dim2=2).sum(dim=1).tolist() == [12.0] * 3


def test_rk4_preserves_norm_no_coupling():
    nad = make_dummy()
    energies = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    nac = torch.zeros((1, 2, 2), dtype=torch.float64)
    cache = {"energies": energies, "nac_dot": nac, "nac_vec": None}
    nad._propagate_electronic(cache, cache, substeps=4)
    pop = nad.populations
    assert torch.allclose(pop.sum(), torch.tensor(1.0, dtype=pop.dtype), atol=1e-12)
    # With zero NAC, populations should remain on state 0
    assert torch.allclose(pop[0, 0], torch.tensor(1.0, dtype=pop.dtype), atol=1e-6)


@pytest.mark.parametrize("batch_independent", [False, True])
@pytest.mark.parametrize("coupling", [2.0e3, 6.9e3])
def test_populations_stay_correct_when_the_coupling_spikes(coupling, batch_independent):
    # The states have the same energy, so a coupling that grows linearly from zero rotates one into the
    # other by the angle dt * coupling / 2.
    nad = make_dummy(nstates=2, timestep=0.05, substeps=None)
    nad._batch_independent = batch_independent
    zero = torch.zeros((1, 2, 2), dtype=torch.float64)
    spike = torch.tensor([[[0.0, coupling], [-coupling, 0.0]]], dtype=torch.float64)
    energies = torch.ones((1, 2), dtype=torch.float64)

    nad._propagate_electronic(
        {"energies": energies, "nac_dot": zero}, {"energies": energies, "nac_dot": spike}
    )

    angle = 0.05 * coupling / 2
    expected = torch.tensor([[math.cos(angle) ** 2, math.sin(angle) ** 2]], dtype=torch.float64)
    assert torch.allclose(nad.populations, expected, rtol=0, atol=3e-3)


@pytest.mark.parametrize("coupling", [6.9e3, math.nan])
def test_lost_populations_stop_the_run_and_name_the_trajectory(monkeypatch, coupling):
    monkeypatch.setattr(namd_module, "_SUBSTEP_MAX", 80)
    nad = make_dummy(nstates=2, timestep=0.05, substeps=None)
    nad._amp_phase = nad._amp_phase.repeat(3, 1, 1)
    before = nad._amp_phase.clone()
    nac_dot = torch.zeros((3, 2, 2), dtype=torch.float64)
    nac_dot[1, 0, 1], nac_dot[1, 1, 0] = coupling, -coupling
    cache = {"energies": torch.ones((3, 2), dtype=torch.float64), "nac_dot": nac_dot}

    with pytest.raises(RuntimeError, match=r"trajectories \[1\] .* 80 electronic substeps"):
        nad._propagate_electronic(cache, cache)
    assert torch.equal(nad._amp_phase, before)

    # A trajectory that has already stopped is ignored.
    nad._termination_enabled = nad._has_terminated = True
    nad._live_mask_cache = torch.tensor([True, False, True])
    nad._propagate_electronic(cache, cache)
    assert torch.equal(nad._amp_phase[1], before[1])


def test_hop_integral_accumulates_coupling():
    nad = make_dummy(substeps=10, timestep=1.0)
    energies = torch.zeros((1, 2))
    nac = torch.zeros((1, 2, 2), dtype=torch.float64)
    nac[0, 0, 1] = 0.05
    nac[0, 1, 0] = -0.05
    cache = {"energies": energies, "nac_dot": nac, "nac_vec": None}
    nad._propagate_electronic(cache, cache, substeps=10)
    assert nad._hop_integral is not None
    assert torch.abs(nad._hop_integral[0, 0, 1]) > 0
    assert torch.abs(nad._hop_integral[0, 1, 0]) > 0
    assert torch.allclose(nad._hop_integral[0, 0, 1], -nad._hop_integral[0, 1, 0], atol=1.0e-12)


def test_nonadiabatic_compile_hook_registers_kernels(monkeypatch):
    calls = []

    def fake_super(self, molecule):
        self._torch_compile_applied = True

    monkeypatch.setattr(
        namd_module.Molecular_Dynamics_Langevin, "_enable_torch_compile_if_requested", fake_super
    )
    monkeypatch.setattr(
        namd_module, "enable_electronic_propagation_compile", lambda **kwargs: calls.append(kwargs)
    )

    nad = DummyNAD()
    nad._torch_compile_applied = False
    nad._torch_compile_config = {"enabled": True, "options": {"mode": "reduce-overhead"}}
    molecule = SimpleNamespace(coordinates=torch.zeros((1, 1, 3)))
    nad._enable_torch_compile_if_requested(molecule)

    assert calls == [{"mode": "reduce-overhead"}]


def test_nonadiabatic_compiled_propagation_is_limited_to_eight_substeps(monkeypatch):
    calls = []
    eager_kernel = namd_module._electronic_propagation_kernel

    def compiled(*args, **kwargs):
        calls.append(("compiled", args[-1]))
        return eager_kernel(*args, **kwargs)

    def eager(*args, **kwargs):
        calls.append(("eager", args[-1]))
        return eager_kernel(*args, **kwargs)

    monkeypatch.setattr(namd_module, "_electronic_propagation_dispatch", compiled)
    monkeypatch.setattr(namd_module, "_electronic_propagation_kernel", eager)

    cache = {
        "energies": torch.zeros((1, 2), dtype=torch.float64),
        "nac_dot": torch.zeros((1, 2, 2), dtype=torch.float64),
    }
    make_dummy(substeps=8)._propagate_electronic(cache, cache, substeps=8)
    make_dummy(substeps=9)._propagate_electronic(cache, cache, substeps=9)

    assert calls == [("compiled", 8), ("eager", 9)]


def test_crossing_detection_triggers():
    nad = make_dummy()
    ref_amp = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    tgt_amp = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])  # swapped
    nac_old = torch.tensor([[[0.0, 0.3], [-0.3, 0.0]]])
    nac_new = torch.tensor([[[0.0, 0.4], [-0.4, 0.0]]])
    cache_old = {"cis_amp": ref_amp, "nac_dot": nac_old.clone()}
    cache_new = {"cis_amp": tgt_amp, "nac_dot": nac_new.clone()}
    crossings = nad._detect_crossings(cache_old, cache_new)
    assert crossings.tolist() == [[1, 0]]
    assert torch.allclose(cache_old["nac_dot"], torch.zeros_like(nac_old))
    assert torch.allclose(cache_new["nac_dot"], torch.zeros_like(nac_new))


def test_surface_hopping_accepted_hop_updates_state_and_recomputes_force(monkeypatch):
    dyn = make_dummy_fssh()
    molecule = make_dummy_molecule()
    molecule.force.fill_(0.1)
    excitation_energies = torch.tensor([[0.2, 0.5]], dtype=torch.float64)
    dyn._amp_phase[0, 0] = torch.tensor([0.8, 0.1, 0.3], dtype=torch.float64)
    dyn._amp_phase[0, 1] = torch.tensor([0.2, -0.2, -0.4], dtype=torch.float64)

    monkeypatch.setattr(dyn, "_attempt_hop", lambda: torch.tensor([1], dtype=torch.long))
    monkeypatch.setattr(
        dyn,
        "_compute_NACR_for_hop",
        lambda molecule, nac_pairs: torch.zeros((1, 2, 2, 1, 3), dtype=torch.float64),
    )
    monkeypatch.setattr(dyn, "_rescale_velocity_along_nac", lambda *args, **kwargs: True)

    recompute_calls = []

    def _fake_recompute_active_force(molecule):
        recompute_calls.append(True)
        molecule.force = torch.tensor([[[0.7, -0.1, 0.2]]], dtype=torch.float64)

    monkeypatch.setattr(dyn, "_recompute_active_force", _fake_recompute_active_force)

    dyn._after_electronic_update(molecule, excitation_energies=excitation_energies, step=3)

    assert dyn._active_states.tolist() == [1]
    assert len(dyn.hop_log) == 1
    assert dyn.hop_log[0].accepted is True
    assert dyn.hop_log[0].step == 4
    assert torch.allclose(dyn._amp_phase[0, 0], torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(dyn._amp_phase[0, 1], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    assert recompute_calls == [True]
    expected_acc = molecule.force * molecule.mass_inverse * CONSTANTS.ACC_SCALE
    assert torch.allclose(molecule.acc, expected_acc)
    assert torch.allclose(dyn._current_potential, torch.tensor([1.5], dtype=torch.float64))
    assert torch.allclose(molecule.Etot, torch.tensor([1.5], dtype=torch.float64))


def test_surface_hopping_trivial_crossing_logs_hop_event(monkeypatch):
    dyn = make_dummy_fssh()
    molecule = make_dummy_molecule()
    excitation_energies = torch.tensor([[0.2, 0.5]], dtype=torch.float64)
    dyn._trivial_crossing_mask = torch.tensor([[1, 0]], dtype=torch.long)

    monkeypatch.setattr(dyn, "_attempt_hop", lambda: torch.tensor([-1], dtype=torch.long))
    monkeypatch.setattr(dyn, "_recompute_active_force", lambda _molecule: None)

    dyn._after_electronic_update(molecule, excitation_energies=excitation_energies, step=5)

    assert dyn._active_states.tolist() == [1]
    assert len(dyn.hop_log) == 1
    assert dyn.hop_log[0].accepted is True
    assert dyn.hop_log[0].reason == "Trivial crossing"
    assert dyn.hop_log[0].from_state == 0
    assert dyn.hop_log[0].to_state == 1
    assert dyn.hop_log[0].step == 6


@pytest.mark.parametrize("signs", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_the_propagation_follows_the_states_through_a_crossing(signs):
    # States 1 and 2 cross without coupling to each other, but both couple to states 0 and 3.
    # Followed through the crossing, their couplings are constant and the exact solution is known.
    dt = 0.2
    tau = torch.zeros((4, 4), dtype=torch.float64)
    tau[0, 1], tau[0, 2], tau[1, 3], tau[2, 3] = 0.25, -0.4, 0.3, 0.15
    tau = tau - tau.T
    start = torch.tensor([-0.3, -0.02, 0.01, 0.35], dtype=torch.float64)
    end = torch.tensor([-0.3, 0.02, -0.01, 0.35], dtype=torch.float64)
    old = torch.tensor([0.6, 0.5 + 0.2j, 0.3 - 0.4j, 0.3j], dtype=torch.complex128)
    old = old / torch.linalg.vector_norm(old)
    exact, n = old, 400
    for k in range(n):
        energy = torch.lerp(start, end, (k + 0.5) / n)
        generator = torch.diag(1j * energy / namd_module.HBAR_EV_FS) + tau
        exact = torch.linalg.matrix_exp(-generator * dt / n) @ exact

    # After the step the states are numbered by energy, and the two that crossed have arbitrary signs.
    order, signs = torch.tensor([0, 2, 1, 3]), torch.tensor([1, *signs, 1], dtype=torch.float64)
    vectors = torch.matrix_exp(tau * dt)
    cache_old = {
        "energies": start[None],
        "nac_dot": tau[None].clone(),
        "cis_amp": torch.eye(4, dtype=torch.float64)[None],
    }
    cache_new = {
        "energies": end[order][None],
        "nac_dot": (tau[order][:, order] * signs[:, None] * signs)[None],
        "cis_amp": (vectors.T[order] * signs[:, None])[None],
    }
    nad = make_dummy(nstates=4, timestep=dt, substeps=None)
    nad._amp_phase = torch.stack((old.real, old.imag, torch.zeros(4, dtype=torch.float64)), dim=-1)[None]
    nad._trivial_crossing_mask = nad._detect_crossings(cache_old, cache_new)
    assert nad._trivial_crossing_mask.tolist() == [[-1, 2, 1, -1]]
    nad._propagate_electronic(cache_old, cache_new)

    expected = exact[order] * signs
    torch.testing.assert_close(nad._coeffs_complex()[0], expected, rtol=0, atol=1e-6)
    probability = 2 * dt * (expected[0].conj() * expected).real * cache_new["nac_dot"][0, 0]
    torch.testing.assert_close(nad._hop_integral[0, 0], probability, rtol=0, atol=1e-6)


def test_three_states_that_change_places_keep_their_populations():
    nad = make_dummy(nstates=3)
    nad._amp_phase[0, :, 0] = torch.tensor([0.8, 0.5, 0.11**0.5])
    zero = torch.zeros((1, 3, 3), dtype=torch.float64)
    old = torch.eye(3, dtype=torch.float64)[None]
    # State 0 becomes 1, state 1 becomes 2 and state 2 becomes 0.
    cache_old = {"energies": zero[0, :1], "nac_dot": zero, "cis_amp": old}
    cache_new = {"energies": zero[0, :1], "nac_dot": zero, "cis_amp": old[:, [2, 0, 1]]}
    nad._trivial_crossing_mask = nad._detect_crossings(cache_old, cache_new)
    nad._propagate_electronic(cache_old, cache_new)
    expected = torch.tensor([[0.11, 0.64, 0.25]], dtype=torch.float64)
    torch.testing.assert_close(nad.populations, expected, rtol=0, atol=1e-12)


def test_surface_hopping_frustrated_hop_keeps_state_and_records_failure(monkeypatch):
    dyn = make_dummy_fssh()
    molecule = make_dummy_molecule()
    excitation_energies = torch.tensor([[0.2, 0.5]], dtype=torch.float64)
    dyn._amp_phase[0, 0] = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    dyn._amp_phase[0, 1] = torch.tensor([0.4, -0.2, -0.2], dtype=torch.float64)

    monkeypatch.setattr(dyn, "_attempt_hop", lambda: torch.tensor([1], dtype=torch.long))
    monkeypatch.setattr(
        dyn,
        "_compute_NACR_for_hop",
        lambda molecule, nac_pairs: torch.zeros((1, 2, 2, 1, 3), dtype=torch.float64),
    )
    monkeypatch.setattr(dyn, "_rescale_velocity_along_nac", lambda *args, **kwargs: False)

    dyn._after_electronic_update(molecule, excitation_energies=excitation_energies, step=1)

    assert dyn._active_states.tolist() == [0]
    assert len(dyn.hop_log) == 1
    assert dyn.hop_log[0].accepted is False
    assert dyn.hop_log[0].reason == "Frustrated hop"
    assert torch.allclose(dyn._amp_phase[0, 0], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
    assert torch.allclose(dyn._amp_phase[0, 1], torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(dyn._current_potential, torch.tensor([1.2], dtype=torch.float64))
    assert torch.allclose(molecule.Etot, torch.tensor([1.2], dtype=torch.float64))
