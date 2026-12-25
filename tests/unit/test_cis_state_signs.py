"""State signs and failed trajectories in surface hopping with CIS.

A CIS vector is defined up to its sign. If the sign changes between steps, the
couplings change sign as well and the propagated populations are wrong, while
energies, forces and coordinates still look right.
"""

import contextlib
import io
from types import SimpleNamespace

import pytest
import torch

import seqm.seqm_functions.scf_loop as scf_loop
from seqm.NonadiabaticDynamics import SurfaceHoppingDynamics

from .test_nonadiabatic_checkpoint_resume import _build_molecule, _seqm_parameters, _SimulatedCrash

STEPS = 12


def _run_quietly(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        function(*args, **kwargs)


@pytest.fixture
def fssh(methanal_batch_data, device, tmp_path, monkeypatch):
    """Three methanal trajectories without hops, and their populations at every step."""
    species, coordinates = methanal_batch_data
    generator = torch.Generator().manual_seed(5)
    velocities = 0.05 * torch.randn(coordinates.shape, generator=generator, dtype=torch.float64)
    populations = []
    propagate = SurfaceHoppingDynamics._propagate_electronic

    def propagate_and_record(self, *args, **kwargs):
        propagate(self, *args, **kwargs)
        populations.append(self.populations)

    def no_hops(self):
        return torch.full_like(self._active_states, -1)

    monkeypatch.setattr(SurfaceHoppingDynamics, "_propagate_electronic", propagate_and_record)
    monkeypatch.setattr(SurfaceHoppingDynamics, "_attempt_hop", no_hops)

    def build(tdc_method="overlap", detect_crossings=True, checkpoint_every=0):
        parameters = _seqm_parameters("AM1", excited=True)
        parameters["excited_states"].update(n_states=5, tolerance=1.0e-7)
        parameters["nonadiabatic"] = {"tdc_method": tdc_method, "detect_crossings": detect_crossings}
        molecule = _build_molecule(device, species.clone(), coordinates.clone(), parameters)
        molecule.velocities = velocities.clone().to(device)
        prefix = str(tmp_path / "run")
        output = {"molid": [], "prefix": prefix, "print every": 0, "checkpoint every": checkpoint_every}
        dyn = SurfaceHoppingDynamics(
            seqm_parameters=parameters, timestep=0.2, initial_state=5, output=output
        ).to(device)
        return dyn, molecule

    def run(dyn, molecule, reuse_P=True):
        populations.clear()
        _run_quietly(dyn.run, molecule, steps=STEPS, reuse_P=reuse_P, seed=0)
        return torch.stack(populations)

    return SimpleNamespace(
        build=build, run=run, populations=populations, checkpoint=str(tmp_path / "run.restart.pt")
    )


@pytest.mark.filterwarnings("ignore:SCF for 1/3 molecules")
@pytest.mark.parametrize("failure, reason", [("scf", 2), ("cis", 3)])
def test_a_failed_trajectory_stops_without_changing_the_others(fssh, monkeypatch, failure, reason):
    # By default, "overlap" can switch the whole batch to another method because of one trajectory.
    expected = fssh.run(*fssh.build("hamiltonian_fd"))
    failed_step = 7
    compute = SurfaceHoppingDynamics._compute_electronic_structure
    calls = []

    def fail_once(self, molecule, learned_parameters, **kwargs):
        calls.append(None)
        if len(calls) != failed_step:
            return compute(self, molecule, learned_parameters, **kwargs)
        if failure == "cis":
            energies = compute(self, molecule, learned_parameters, **kwargs)
            molecule.cis_converged = torch.tensor([True, False, True], device=energies.device)
            return energies
        # Too few iterations for a bad initial density, but enough for the other trajectories.
        molecule.dm = molecule.dm.clone()
        molecule.dm[1] += 5.0
        with monkeypatch.context() as patch:
            patch.setattr(scf_loop, "MAX_ITER", 15)
            return compute(self, molecule, learned_parameters, **kwargs)

    monkeypatch.setattr(SurfaceHoppingDynamics, "_compute_electronic_structure", fail_once)
    dyn, molecule = fssh.build("hamiltonian_fd")
    actual = fssh.run(dyn, molecule)
    assert dyn._termination_reason.tolist() == [0, reason, 0]
    assert dyn._termination_step.tolist() == [-1, failed_step, -1]
    torch.testing.assert_close(actual[:, [0, 2]], expected[:, [0, 2]], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "tdc_method, detect_crossings", [("overlap", True), ("hamiltonian_fd", False), ("nac_dot_v", False)]
)
def test_populations_do_not_depend_on_reusing_the_last_step(fssh, tdc_method, detect_crossings):
    reused = fssh.run(*fssh.build(tdc_method, detect_crossings))
    recomputed = fssh.run(*fssh.build(tdc_method, detect_crossings), reuse_P=False)
    torch.testing.assert_close(recomputed, reused, rtol=0, atol=1e-5)


def test_a_restart_with_reuse_P_off_keeps_the_state_signs(fssh, device):
    expected = fssh.run(*fssh.build(), reuse_P=False)
    dyn, molecule = fssh.build(checkpoint_every=5)
    save = dyn.save_checkpoint

    def save_and_stop(*args, **kwargs):
        save(*args, **kwargs)
        raise _SimulatedCrash

    dyn.save_checkpoint = save_and_stop
    with pytest.raises(_SimulatedCrash):
        fssh.run(dyn, molecule, reuse_P=False)
    _run_quietly(SurfaceHoppingDynamics.run_from_checkpoint, fssh.checkpoint, device=device)
    assert len(fssh.populations) == STEPS
    torch.testing.assert_close(torch.stack(fssh.populations), expected, rtol=0, atol=1e-5)
