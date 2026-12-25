from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from seqm.MolecularDynamics import HDF5Writer, OutputConfig


def _molecules():
    # Reuse CPU storage across steps so a delayed read would overwrite earlier snapshots.
    xyz = torch.arange(27, dtype=torch.float64).reshape(3, 3, 3)
    return SimpleNamespace(
        nmol=3,
        species=torch.tensor([[6, 1, 0], [8, 1, 1], [1, 0, 0]]),
        norb=torch.tensor([3, 4, 1]),
        nocc=torch.tensor([2, 3, 1]),
        active_state=torch.tensor([2, 0, 1]),
        coordinates=xyz,
        velocities=xyz + 10,
        force=-xyz,
        Etot=xyz[:, 0, 0],
        dipole=xyz[:, 0],
        cis_energies=xyz[:, 1, :2],
        transition_dipole=xyz[:, :2],
        oscillator_strength=xyz[:, 2, :2],
        transition_density_matrices=torch.zeros(3, 2, 4, 4),
    )


def _writer(**options):
    config = OutputConfig(molid=[2, 0], h5_config={"coordinates": 1, **options})
    return HDF5Writer(config, {}, timestep=0.05)


@pytest.mark.parametrize("rows", [0, -1, True, 1.5, "4"])
def test_invalid_buffer_rows(rows):
    with pytest.raises(ValueError, match="buffer_rows"):
        _writer(buffer_rows=rows)


def _write_snapshots(prefix, **options):
    mol = _molecules()
    with _writer(
        data=1,
        velocities=2,
        forces=3,
        nonadiabatic=1,
        write_mo=True,
        transition_properties=True,
        transition_density_matrices=2,
        **options,
    ) as writer:
        writer.open(mol, str(prefix), steps=6, excited_states=2, include_initial=True)
        for step in range(7):
            mol.coordinates.add_(1)
            mol.transition_density_matrices.add_(1)
            live = mol._trajectory_live_mask = torch.tensor([True, True, step < 4])
            writer.append_data(step, mol, mol.Etot, mol.Etot + 1, mol.Etot + 2, mol.Etot + 3)
            writer.append_vectors(step, mol)
            if step % 2 == 0:
                writer.append_tdm(step, mol)
            amps = torch.complex(mol.cis_energies, -mol.cis_energies)
            nac = mol.coordinates[:, :2, :2] if step else None
            writer.append_nonadiabatic(step, mol.active_state, amps, nac, live)
            if step == 3:
                writer.flush()


def test_buffered_snapshots_match_direct_with_termination(tmp_path):
    _write_snapshots(tmp_path / "direct")
    _write_snapshots(tmp_path / "buffered", buffer_rows=3)
    for mol, count in ((0, 7), (2, 4)):
        reference = tmp_path / f"direct.{mol}.h5"
        candidate = tmp_path / f"buffered.{mol}.h5"
        with h5py.File(reference) as direct, h5py.File(candidate) as buffered:
            paths, other = ["/"], ["/"]
            direct.visit(paths.append)
            buffered.visit(other.append)
            assert paths == other
            for path in paths:
                expected, actual = direct[path], buffered[path]
                assert dict(expected.attrs) == dict(actual.attrs)
                if isinstance(expected, h5py.Dataset):
                    assert expected.dtype == actual.dtype
                    np.testing.assert_array_equal(expected[...], actual[...], err_msg=path)
            assert buffered["coordinates"].attrs["n_written"] == count
            np.testing.assert_array_equal(buffered["coordinates/steps"][:count], np.arange(count))


@pytest.mark.parametrize("first,second", [(2, 1), (1, 3), (2, 3)])
def test_resume_replaces_unpublished_tail(tmp_path, first, second):
    mol = _molecules()
    prefix = str(tmp_path / "traj")
    with pytest.raises(RuntimeError, match="interrupted"), _writer(buffer_rows=first) as writer:
        writer.open(mol, prefix, steps=5)
        writer.append_vectors(1, mol)
        writer.flush()
        # Exceed a full block without publishing any more rows.
        for step in (2, 3, 4):
            mol.coordinates.fill_(-step)
            writer.append_vectors(step, mol)
        with h5py.File(f"{prefix}.0.h5", "r", libver="latest", swmr=True) as reader:
            assert reader["coordinates"].attrs["n_written"] == 1
        raise RuntimeError("interrupted")

    with _writer(buffer_rows=second) as writer:
        writer.open(mol, prefix, steps=5, resume=True, step_offset=1)
        with pytest.raises(RuntimeError, match="Non-increasing"):
            writer.append_vectors(1, mol)
        for step in range(2, 6):
            mol.coordinates.fill_(step)
            writer.append_vectors(step, mol)
    with h5py.File(f"{prefix}.0.h5") as reader:
        assert reader["coordinates"].attrs["n_written"] == 5
        np.testing.assert_array_equal(reader["coordinates/steps"][:], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(reader["coordinates/values"][:, 0, 0], [0, 2, 3, 4, 5])


def test_failed_block_write_keeps_previous_counts(tmp_path, monkeypatch):
    mol = _molecules()
    prefix = str(tmp_path / "traj")
    write = h5py.Dataset.__setitem__

    def fail_second_file(dataset, key, value):
        if dataset.name == "/coordinates/values" and dataset.file.filename == f"{prefix}.0.h5":
            raise OSError("block write failed")
        return write(dataset, key, value)

    with pytest.raises(OSError, match="block write failed"), _writer(buffer_rows=4) as writer:
        writer.open(mol, prefix, steps=4)
        writer.append_vectors(1, mol)
        writer.flush()
        writer.append_vectors(2, mol)
        writer.append_vectors(3, mol)
        monkeypatch.setattr(h5py.Dataset, "__setitem__", fail_second_file)
        writer.flush()
    for i in (2, 0):
        with h5py.File(f"{prefix}.{i}.h5") as saved:
            assert saved["coordinates"].attrs["n_written"] == 1
