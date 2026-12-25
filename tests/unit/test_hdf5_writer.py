from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from seqm.MolecularDynamics import HDF5Writer, OutputConfig


def _molecules():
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


def _writer(molid=(2, 0), **options):
    config = OutputConfig(molid=list(molid), h5_config={"coordinates": 1, **options})
    return HDF5Writer(config, {}, timestep=0.05)


def test_resume_replaces_unpublished_tail(tmp_path):
    mol = _molecules()
    prefix = str(tmp_path / "traj")
    with pytest.raises(RuntimeError, match="interrupted"), _writer() as writer:
        writer.open(mol, prefix, steps=5)
        writer.append_vectors(1, mol)
        writer.flush()
        for step in (2, 3, 4):
            mol.coordinates.fill_(-step)
            writer.append_vectors(step, mol)
        with h5py.File(f"{prefix}.0.h5", "r", libver="latest", swmr=True) as reader:
            assert reader["coordinates"].attrs["n_written"] == 1
        raise RuntimeError("interrupted")

    with _writer() as writer:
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


def test_failed_write_keeps_previous_row(tmp_path, monkeypatch):
    mol = _molecules()
    prefix = str(tmp_path / "traj")
    write = h5py.Dataset.__setitem__

    def fail_values(dataset, key, value):
        if dataset.name == "/coordinates/values" and dataset.file.filename == f"{prefix}.0.h5":
            raise OSError("write failed")
        return write(dataset, key, value)

    with _writer() as writer:
        writer.open(mol, prefix, steps=4)
        writer.append_vectors(1, mol)
        with monkeypatch.context() as patch, pytest.raises(OSError, match="write failed"):
            patch.setattr(h5py.Dataset, "__setitem__", fail_values)
            writer.append_vectors(2, mol)
    # Molecule 2 is written first and keeps its complete row.
    for i, count in ((2, 2), (0, 1)):
        with h5py.File(f"{prefix}.{i}.h5") as saved:
            assert saved["coordinates"].attrs["n_written"] == count
