import os
import shutil

import h5py
import pytest

from seqm.MolecularDynamics import (
    KSA_XL_BOMD,
    XL_BOMD,
    Molecular_Dynamics_Basic,
    Molecular_Dynamics_Langevin,
    XYZWriter,
)
from seqm.Molecule import Molecule
from seqm.seqm_functions.constants import Constants

from ..reference_data import OMX_METHODS, assert_allclose, assert_same_trajectory


class _SimulatedCrash(RuntimeError):
    pass


def _output_config(prefix, molid, checkpoint_every):
    return {
        "molid": molid,
        "prefix": prefix,
        "print every": 0,
        "checkpoint every": checkpoint_every,
        "xyz": 0,
        "h5": {"data": 1, "coordinates": 1, "velocities": 1, "forces": 1},
    }


def _build_molecule(device, species, coordinates, seqm_parameters):
    const = Constants().to(device)
    return Molecule(const, seqm_parameters, coordinates, species).to(device)


def _seqm_parameters(method, excited=False):
    params = {"method": method, "scf_eps": 1.0e-7, "scf_converger": [1], "torch_compile": False}
    if excited:
        params.update({"excited_states": {"n_states": 4, "method": "cis"}, "active_state": 1})
    return params


def _read_last_frame(prefix, molid, batched=False):
    if batched:
        with h5py.File(f"{prefix}.batch.h5", "r") as h5:
            assert h5["molid"][:].tolist() == molid
            count = h5["data"].attrs["n_written"]
            return [
                (h5["coordinates/values"][count - 1, i, :n], h5["velocities/values"][count - 1, i, :n], count)
                for i, n in enumerate(h5["nat"])
            ]
    results = []
    for mol in molid:
        with h5py.File(f"{prefix}.{mol}.h5", "r") as h5:
            coords = h5["coordinates/values"][-1]
            vels = h5["velocities/values"][-1]
            steps = h5["data/steps"].shape[0]
        results.append((coords, vels, steps))
    return results


def _run_continuous(md_cls, seqm_parameters, device, species, coordinates, prefix, molid, steps, **md_kwargs):
    molecule = _build_molecule(device, species, coordinates, seqm_parameters)
    md = md_cls(
        seqm_parameters=seqm_parameters,
        timestep=0.5,
        Temp=300.0,
        output=_output_config(prefix, molid, checkpoint_every=0),
        **md_kwargs,
    ).to(device)
    md.run(molecule, steps=steps, reuse_P=True, remove_com=None, seed=0)
    return _read_last_frame(prefix, molid)


def _run_checkpoint_resume(
    md_cls, seqm_parameters, device, species, coordinates, prefix, molid, steps, split, h5=None, **md_kwargs
):
    molecule = _build_molecule(device, species, coordinates, seqm_parameters)
    output = _output_config(prefix, molid, checkpoint_every=split)
    output["h5"].update(h5 or {})
    batched = output["h5"].get("batched", False)
    md = md_cls(seqm_parameters=seqm_parameters, timestep=0.5, Temp=300.0, output=output, **md_kwargs).to(
        device
    )
    orig_save = md.save_checkpoint

    def _save_and_crash(*args, **kwargs):
        # Check publication before the simulated crash triggers a final close.
        suffix = "batch" if batched else molid[0]
        with h5py.File(f"{prefix}.{suffix}.h5", "r", swmr=True) as h5:
            for name in ("data", "coordinates", "velocities", "forces"):
                assert h5[name].attrs["n_written"] == split + 1
        orig_save(*args, **kwargs)
        raise _SimulatedCrash("Simulated crash after checkpoint.")

    md.save_checkpoint = _save_and_crash
    try:
        md.run(molecule, steps=steps, reuse_P=True, remove_com=None, seed=0)
    except _SimulatedCrash:
        pass

    ckpt_path = f"{prefix}.restart.pt"

    Molecular_Dynamics_Basic.run_from_checkpoint(ckpt_path, device=device)
    return _read_last_frame(prefix, molid, batched)


def _compare_runs(continuous, resumed, steps):
    expected_steps = steps + 1
    for (coords_a, vels_a, steps_a), (coords_b, vels_b, steps_b) in zip(continuous, resumed):
        assert steps_a == expected_steps
        assert steps_b == expected_steps
        assert_allclose(coords_a, coords_b, rtol=1e-5, atol=1e-5)
        assert_allclose(vels_a, vels_b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("method", OMX_METHODS)
@pytest.mark.parametrize("batched", [False, True])
def test_md_checkpoint_resume_basic(batch_molecule_data, device, tmp_path, method, batched):
    species, coordinates = batch_molecule_data
    seqm_parameters = _seqm_parameters(method)

    steps = 6
    split = 3
    molid = [0, 1]

    continuous = _run_continuous(
        Molecular_Dynamics_Basic,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_basic_cont"),
        molid,
        steps,
    )
    resumed = _run_checkpoint_resume(
        Molecular_Dynamics_Basic,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_basic_ckpt"),
        molid,
        steps,
        split,
        h5={"batched": batched},
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("method", OMX_METHODS)
def test_md_checkpoint_resume_langevin(batch_molecule_data, device, tmp_path, method):
    species, coordinates = batch_molecule_data
    seqm_parameters = _seqm_parameters(method)

    steps = 6
    split = 3
    molid = [0, 1]

    continuous = _run_continuous(
        Molecular_Dynamics_Langevin,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_langevin_cont"),
        molid,
        steps,
        damp=10.0,
    )
    resumed = _run_checkpoint_resume(
        Molecular_Dynamics_Langevin,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_langevin_ckpt"),
        molid,
        steps,
        split,
        damp=10.0,
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("method", OMX_METHODS)
def test_md_checkpoint_resume_xl_bomd(batch_molecule_data, device, tmp_path, method):
    species, coordinates = batch_molecule_data
    seqm_parameters = _seqm_parameters(method)

    steps = 6
    split = 3
    molid = [0, 1]

    continuous = _run_continuous(
        XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_xl_bomd_cont"),
        molid,
        steps,
        damp=None,
        xl_bomd_params={"k": 6},
    )
    resumed = _run_checkpoint_resume(
        XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_xl_bomd_ckpt"),
        molid,
        steps,
        split,
        damp=None,
        xl_bomd_params={"k": 6},
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("method", OMX_METHODS)
def test_md_checkpoint_resume_ksa_xl_bomd(batch_molecule_data, device, tmp_path, method):
    species, coordinates = batch_molecule_data
    seqm_parameters = _seqm_parameters(method)

    steps = 6
    split = 3
    molid = [0, 1]

    xl_params = {"k": 6, "max_rank": 3, "err_threshold": 0.0, "T_el": 1500}

    continuous = _run_continuous(
        KSA_XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_ksa_xl_bomd_cont"),
        molid,
        steps,
        damp=None,
        xl_bomd_params=xl_params,
    )
    resumed = _run_checkpoint_resume(
        KSA_XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_ksa_xl_bomd_ckpt"),
        molid,
        steps,
        split,
        damp=None,
        xl_bomd_params=xl_params,
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("method", OMX_METHODS)
def test_md_checkpoint_resume_excited_basic(methanal_batch_data, device, tmp_path, method):
    species, coordinates = methanal_batch_data
    seqm_parameters = _seqm_parameters(method, excited=True)

    steps = 6
    split = 3
    molid = [0, 1, 2]

    continuous = _run_continuous(
        Molecular_Dynamics_Basic,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_excited_basic_cont"),
        molid,
        steps,
    )
    resumed = _run_checkpoint_resume(
        Molecular_Dynamics_Basic,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_excited_basic_ckpt"),
        molid,
        steps,
        split,
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("method", OMX_METHODS)
def test_md_checkpoint_resume_excited_xl_bomd(methanal_batch_data, device, tmp_path, method):
    species, coordinates = methanal_batch_data
    seqm_parameters = _seqm_parameters(method, excited=True)

    steps = 6
    split = 3
    molid = [0, 1, 2]

    continuous = _run_continuous(
        XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_excited_xl_bomd_cont"),
        molid,
        steps,
        damp=None,
        xl_bomd_params={"k": 6},
    )
    resumed = _run_checkpoint_resume(
        XL_BOMD,
        seqm_parameters,
        device,
        species.clone(),
        coordinates.clone(),
        str(tmp_path / "md_excited_xl_bomd_ckpt"),
        molid,
        steps,
        split,
        damp=None,
        xl_bomd_params={"k": 6},
    )
    _compare_runs(continuous, resumed, steps)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("failure", ["integrator", "checkpoint", "killed"])
def test_md_resume_discards_output_after_checkpoint(
    batch_molecule_data, device, tmp_path, capsys, failure, batched
):
    """Output reaches step 5 before the run stops, but the last checkpoint is at step 3."""
    species, coordinates = batch_molecule_data
    seqm_parameters = _seqm_parameters("AM1")
    steps = 8

    def build(name):
        molecule = _build_molecule(device, species.clone(), coordinates.clone(), seqm_parameters)
        output = _output_config(str(tmp_path / name), [0, 1], checkpoint_every=3)
        output["xyz"] = 1
        output["h5"].update(velocities=2, flush_every=1, batched=batched)
        md = Molecular_Dynamics_Basic(seqm_parameters, timestep=0.5, Temp=300.0, output=output).to(device)
        return md, molecule

    md, molecule = build("reference")
    md.run(molecule, steps=steps, seed=0)

    md, molecule = build("stopped")
    integrate, save = md._do_integrator_step, md._atomic_save_checkpoint
    suffixes = ["batch.h5"] if batched else ["0.h5", "1.h5"]
    h5_files = [tmp_path / f"stopped.{suffix}" for suffix in suffixes]

    def fail_in_step_six(i, *args, **kwargs):
        if i == 5 and failure != "checkpoint":
            if failure == "killed":
                # An open SWMR file has the write flags that a hard kill leaves behind.
                for path in h5_files:
                    shutil.copy(path, f"{path}.killed")
            raise _SimulatedCrash
        return integrate(i, *args, **kwargs)

    def fail_second_save(ckpt, path):
        if failure == "checkpoint" and ckpt["step_done"] == 6:
            raise _SimulatedCrash
        save(ckpt, path)

    md._do_integrator_step = fail_in_step_six
    md._atomic_save_checkpoint = fail_second_save
    with pytest.raises(_SimulatedCrash):
        md.run(molecule, steps=steps, seed=0)
    if failure == "killed":
        for path in h5_files:
            os.replace(f"{path}.killed", path)
            with pytest.raises(OSError, match="h5clear"):
                h5py.File(path, "r+", libver="latest")
        with open(tmp_path / "stopped.0.xyz", "a") as xyz:
            xyz.write("5\nstep: 6  E_tot")
    capsys.readouterr()

    Molecular_Dynamics_Basic.run_from_checkpoint(str(tmp_path / "stopped.restart.pt"), device=device)
    messages = capsys.readouterr().out
    last_step = 6 if failure == "checkpoint" else 5
    assert f"Resuming at step 3: discarded HDF5 output through step {last_step}." in messages
    recovered = f"Recovered {len(h5_files)} HDF5 file(s) not closed cleanly."
    assert (recovered in messages) == (failure == "killed")
    for suffix in suffixes:
        assert_same_trajectory(tmp_path / f"stopped.{suffix}", tmp_path / f"reference.{suffix}")
    for mol in (0, 1):
        frames = [
            (tmp_path / f"{name}.{mol}.xyz").read_text().split("\n") for name in ("stopped", "reference")
        ]
        labels = [[line.split()[1] for line in lines if line.startswith("step:")] for lines in frames]
        assert labels[0] == labels[1] == [str(step) for step in range(steps + 1)]
        assert len(frames[0]) == len(frames[1])


def test_xyz_resume_rejects_unrecognized_frames(tmp_path):
    path = tmp_path / "other.xyz"
    path.write_text("1\nsome other comment\nH 0 0 0\n")
    with pytest.raises(RuntimeError, match="Unrecognized XYZ frame"):
        XYZWriter._discard_after(str(path), 3)
    assert path.read_text().startswith("1\nsome other comment")
