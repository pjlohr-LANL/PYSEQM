import numpy as np
import pytest
import torch

from seqm.utils.counter_rng import _mix64, _mix_scalar, _signed, counter_uniform


def test_tensor_hash_matches_integer_reference():
    rng = np.random.default_rng(5)
    values = [int(v) for v in rng.integers(0, 2**63, size=4096, dtype=np.uint64)]
    values += [0, 1, 2**63 - 1, 2**63, 2**64 - 1]
    t = torch.tensor([_signed(v) for v in values], dtype=torch.int64)
    ref = torch.tensor([_signed(_mix_scalar(v)) for v in values], dtype=torch.int64)
    assert torch.equal(_mix64(t), ref)


def test_draws_are_independent_of_batch_size_order_and_membership():
    ids = torch.arange(10_000, dtype=torch.int64)
    full = counter_uniform(422, ids, 31)
    perm = torch.randperm(ids.numel(), generator=torch.Generator().manual_seed(1))
    assert torch.equal(counter_uniform(422, ids[perm], 31), full[perm])
    assert torch.equal(counter_uniform(422, ids[123:124], 31), full[123:124])
    assert torch.equal(counter_uniform(422, ids, torch.tensor(31)), full)


def test_seed_step_and_stream_change_the_draws():
    ids = torch.arange(4096)
    base = counter_uniform(1, ids, 0)
    for other in (
        counter_uniform(2, ids, 0),
        counter_uniform(1, ids, 1),
        counter_uniform(1, ids, 0, stream=1),
    ):
        assert (other != base).float().mean() > 0.999


def test_uniformity_and_lag_correlation():
    stats = pytest.importorskip("scipy.stats")
    ids = torch.arange(100_000)
    u = counter_uniform(422, ids, 7)
    assert float(u.min()) >= 0.0 and float(u.max()) < 1.0
    assert stats.kstest(u.numpy(), "uniform").pvalue > 1e-3
    pairs = (
        (u, counter_uniform(422, ids, 8)),  # same trajectory, next step
        (u[:-1], u[1:]),  # neighbouring trajectories, same step
        (u, counter_uniform(423, ids, 7)),  # neighbouring seeds
    )
    for a, b in pairs:
        r = np.corrcoef(a.numpy(), b.numpy())[0, 1]
        assert abs(r) < 0.015  # five standard errors at n = 1e5
    # Per-trajectory sequence over steps is uniform too.
    seq = torch.stack([counter_uniform(9, torch.tensor([3]), s) for s in range(20_000)]).squeeze(1)
    assert stats.kstest(seq.numpy(), "uniform").pvalue > 1e-3


def test_53_bit_resolution():
    u = counter_uniform(0, torch.arange(1 << 16), 0)
    scaled = u * float(1 << 53)
    assert torch.equal(scaled, torch.round(scaled))
    assert u.dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.float16, torch.bfloat16])
def test_uniform_draw_stays_below_one_at_maximum_bits(monkeypatch, dtype):
    def extreme_bits(*args):
        return torch.tensor([0, -1], dtype=torch.int64)

    monkeypatch.setattr("seqm.utils.counter_rng.counter_bits", extreme_bits)
    draws = counter_uniform(0, torch.arange(2), 0, dtype=dtype)
    assert draws.dtype == dtype
    assert draws.tolist() == [0.0, 1.0 - torch.finfo(dtype).eps / 2]
