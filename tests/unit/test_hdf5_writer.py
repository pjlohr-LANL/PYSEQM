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


@pytest.mark.parametrize("mode", ["full", "diag"])
def test_batched_live_rows_match_individual_files(tmp_path, mode):
    _write_snapshots(tmp_path / "single", transition_density_matrices_mode=mode)
    _write_snapshots(tmp_path / "traj", transition_density_matrices_mode=mode, batched=True)
    tdm = "data/excitation/transition_density_matrices"
    assert list(tmp_path.glob("traj.*.h5")) == [tmp_path / "traj.batch.h5"]
    with h5py.File(tmp_path / "traj.batch.h5") as batch:
        np.testing.assert_array_equal(batch["molid"], [2, 0])
        np.testing.assert_array_equal(batch["atoms"], [[1, 0], [6, 1]])
        np.testing.assert_array_equal(batch["nat"], [1, 2])
        np.testing.assert_array_equal(batch["norb"], [1, 3])
        assert batch["coordinates/values"].shape == (7, 2, 2, 3)
        assert batch[tdm]["values"].shape == (4, 2, 2, 3) + ((3,) if mode == "full" else ())
        for column, mol in enumerate((2, 0)):
            with h5py.File(tmp_path / f"single.{mol}.h5") as single:
                for name in ("data/mo/nocc", "data/excitation/active_state"):
                    np.testing.assert_array_equal(batch[name][column], single[name][()])
                for name in ("data", "coordinates", "velocities", "forces", tdm, "data/nonadiabatic"):
                    _compare_stream(batch[name], single[name], column)


def _compare_stream(batch, single, column):
    expected = np.arange(0, 7, single.attrs["stride"])
    assert batch.attrs["n_written"] == len(expected)
    np.testing.assert_array_equal(batch["steps"], expected)
    live = batch["live"][:, column]
    count = single.attrs["n_written"]
    np.testing.assert_array_equal(expected[live], single["steps"][:count])

    def compare(name, dataset):
        if not isinstance(dataset, h5py.Dataset) or name == "steps" or dataset.ndim == 0:
            return
        if name.startswith(("nonadiabatic/", "excitation/transition_density_matrices/")):
            return  # These streams have their own cadences and masks.
        extent = tuple(slice(0, size) for size in dataset.shape[1:])
        values = batch[name][(slice(None), column, *extent)]
        np.testing.assert_array_equal(values[live], dataset[:count], err_msg=dataset.name)

    single.visititems(compare)


@pytest.mark.parametrize("ids", [[], [2, 2], [-1], [3], [0.5]])
def test_invalid_batch_selection(tmp_path, ids):
    with _writer(molid=ids, batched=True) as writer, pytest.raises(ValueError, match="indices"):
        writer.open(_molecules(), str(tmp_path / "invalid"), steps=3)
    assert not list(tmp_path.iterdir())


def test_batched_resume_checks_columns_and_missing_rows(tmp_path):
    mol = _molecules()
    prefix = str(tmp_path / "traj")
    with _writer(batched=True, forces=2) as writer:
        writer.open(mol, prefix, steps=6, include_initial=True)
        for step in range(3):
            writer.append_vectors(step, mol)
    for ids, offset, reason in (([0, 2], 2, "molid"), ([2, 0], 4, "missing rows")):
        with _writer(molid=ids, batched=True, forces=2) as writer, pytest.raises(RuntimeError, match=reason):
            writer.open(mol, prefix, steps=6, resume=True, step_offset=offset)
    mol.species[0, 0] = 7
    with _writer(batched=True, forces=2) as writer, pytest.raises(RuntimeError, match="atoms"):
        writer.open(mol, prefix, steps=6, resume=True, step_offset=2)


def test_large_batched_tdm_chunk():
    shape = (2, 1024, 6, 300, 300)
    chunk = HDF5Writer._chunk_shape(shape, np.float64)
    assert chunk[1] < shape[1] and chunk[2:] == shape[2:]
    assert 0 < np.prod(chunk) * 8 < 2**32
