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


def _assert_missing(values, name):
    assert values.size, name
    assert np.isnan(values).all() if values.dtype.kind == "f" else (values == -1).all(), name


@pytest.mark.parametrize("mode", ["full", "diag"])
def test_batched_marks_inactive_molecules_and_padding_as_missing(tmp_path, mode):
    # Molecule 2 (column 0) terminates at step 4. It has one atom and one orbital, molecule 0 has two and three.
    _write_snapshots(tmp_path / "traj", transition_density_matrices_mode=mode, batched=True)
    tdm = "data/excitation/transition_density_matrices"
    static = {"atoms", "data/excitation/active_state", "data/mo/nocc"}
    checked = []

    def check(name, dataset):
        if (
            not isinstance(dataset, h5py.Dataset)
            or dataset.ndim < 2
            or name.endswith("live")
            or name in static
        ):
            return
        stream = next(s for s in (tdm, "data/nonadiabatic", name.split("/")[0]) if name.startswith(s))
        live = dataset.file[stream]["live"][:]
        _assert_missing(dataset[:][~live], name)
        if name != "data/nonadiabatic/NACT":  # Unavailable at step 0.
            rows = dataset[:, 1][live[:, 1]]
            assert len(rows) and np.isfinite(rows.reshape(len(rows), -1)[:, 0]).all(), name
        checked.append(name)

    with h5py.File(tmp_path / "traj.batch.h5") as h5:
        h5.visititems(check)
        assert len(checked) == 15
        for name in ("coordinates", "velocities", "forces"):
            _assert_missing(h5[name]["values"][:, 0, 1:], name)
        values = h5[tdm]["values"][0, 0]
        assert np.isfinite(values[:, 0]).all() if mode == "diag" else np.isfinite(values[:, 0, 0]).all()
        _assert_missing(values[:, 1:], tdm)
        if mode == "full":
            _assert_missing(values[:, :, 1:], tdm)


def test_batched_frames_never_written_read_as_missing(tmp_path):
    with _writer(batched=True, data=1) as writer:
        writer.open(_molecules(), str(tmp_path / "traj"), steps=4, include_initial=True)
        writer.append_vectors(0, _molecules())
    with h5py.File(tmp_path / "traj.batch.h5") as h5:
        assert not h5["coordinates/live"][1:].any()
        _assert_missing(h5["coordinates/values"][1:], "coordinates")
        _assert_missing(h5["data/thermo/Ep"][:], "Ep")


def test_batched_output_does_not_modify_the_simulation(tmp_path):
    # With every molecule selected in order, CPU output arrays share memory with the simulation.
    mol = _molecules()
    mol._trajectory_live_mask = torch.tensor([True, False, True])
    before = {name: value.clone() for name, value in vars(mol).items() if torch.is_tensor(value)}
    amplitudes = torch.ones(3, 2, dtype=torch.complex128)
    nac = torch.ones(3, 2, 2)
    options = {"data": 1, "velocities": 1, "forces": 1, "nonadiabatic": 1, "transition_density_matrices": 1}
    with _writer(molid=(0, 1, 2), batched=True, transition_properties=True, **options) as writer:
        writer.open(mol, str(tmp_path / "traj"), steps=1, excited_states=2, include_initial=True)
        writer.append_data(0, mol, mol.Etot, mol.Etot, mol.Etot, None)
        writer.append_vectors(0, mol)
        writer.append_tdm(0, mol)
        writer.append_nonadiabatic(0, mol.active_state, amplitudes, nac, mol._trajectory_live_mask)
    for name, value in before.items():
        assert torch.equal(getattr(mol, name), value), name
    assert (amplitudes == 1).all() and (nac == 1).all()


@pytest.mark.parametrize("stride", [1, 10, 1000])
@pytest.mark.parametrize("molecules", [1, 64, 1024, 20000])
@pytest.mark.parametrize("item", [(), (15, 3), (5, 161, 161), (5, 300, 300)])
def test_batched_chunks_hold_part_of_a_commit_and_fit_the_cache(stride, molecules, item):
    writer = _writer(batched=True, flush_every=100)
    chunk = writer._batch_chunk_shape((500, molecules, *item), np.float64, stride)
    entry = 8 * int(np.prod(item, dtype=np.int64))
    assert chunk[2:] == item and 1 <= chunk[1] <= molecules
    assert max(1, 100 // stride) % chunk[0] == 0
    assert chunk[0] * chunk[1] * entry <= max(entry, writer._BATCH_CHUNK_BYTES)
    # A frame is appended to every chunk in its block, which must stay cached until complete.
    assert chunk[0] == 1 or chunk[0] * molecules * entry <= writer._BATCH_CACHE_BYTES


def test_batched_chunk_cache_applies_when_writing_and_resuming(tmp_path):
    prefix = str(tmp_path / "traj")
    for resume in (False, True):
        with _writer(batched=True) as writer:
            writer.open(_molecules(), prefix, steps=4, resume=resume)
            dataset = writer._states[0].series["coordinates"].values
            assert dataset.id.get_access_plist().get_chunk_cache()[1] == writer._BATCH_CACHE_BYTES
