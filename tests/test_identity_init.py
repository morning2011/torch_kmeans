#
"""Tests for identity based replay of randomized center initialization.

Moving a point cloud to a different position in a (re-)shuffled or
re-batched clustering call must reproduce the exact same initialization,
multi-start best inertia and cluster assignment when the same identity and
random configuration are used. Each cloud's random process must be
independent of the other clouds, must not change the sampling law of the
selected init method and must not touch the caller's global random state.
"""
import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs
from torch_kmeans import ConstrainedKMeans, KMeans, SoftKMeans

PRIMARY_MODELS = [
    lambda k: KMeans(
        init_method="rnd", num_init=4, n_clusters=k, seed=123, verbose=False
    ),
    lambda k: KMeans(
        init_method="k-means++", num_init=4, n_clusters=k, seed=123, verbose=False
    ),
    lambda k: SoftKMeans(
        init_method="rnd", num_init=3, n_clusters=k, seed=123, verbose=False
    ),
]


def get_data(
    bs: int = 5,
    n: int = 40,
    d: int = 3,
    k=3,
    different_k: bool = True,
    seed: int = 123,
    fp_dtype=torch.float32,
):
    """Batched point clouds with (optionally) different numbers of clusters."""
    torch.manual_seed(seed)
    if different_k:
        k = torch.randint(2, 6, size=(bs,)).long()
    elif isinstance(k, int):
        k = torch.full((bs,), k, dtype=torch.long)
    x = []
    for i, k_ in enumerate(k.tolist()):
        x_, _ = make_blobs(n_samples=n, centers=k_, n_features=d, random_state=seed + i)
        x.append(x_)
    x = torch.from_numpy(np.stack(x)).to(fp_dtype)
    x += 0.05 * torch.randn(x.size())
    weights = torch.rand(bs, n) * 0.008 + 0.001
    return x, k.long(), weights


def _valid_inertia(inertia, k):
    """Slice the per-instance cluster dimension down to each instance's own k.

    Standard/constrained k-means return a scalar ``(BS, )`` inertia while soft
    k-means returns the per-sample similarity ``(BS, N, K)``; both are handled.
    """
    if inertia.dim() == 1:
        return list(inertia)
    if inertia.dim() == 3:
        # soft k-means: (BS, N, K)
        return [inertia[i, :, : int(k[i])] for i in range(inertia.size(0))]
    # (BS, K)
    return [inertia[i, : int(k[i])] for i in range(inertia.size(0))]


def _inertia_equal(i1, i2, k) -> bool:
    return all(
        torch.allclose(a, b)
        for a, b in zip(_valid_inertia(i1, k), _valid_inertia(i2, k))
    )


@pytest.mark.parametrize("model_fn", PRIMARY_MODELS)
def test_batch_permutation_invariance(model_fn):
    x, k, _ = get_data()
    ids = list(range(x.size(0)))
    model = model_fn(k.max().item())
    full = model(x, k=k, ids=ids)
    perm = torch.randperm(x.size(0))
    perm_res = model(x[perm], k=k[perm], ids=[ids[i] for i in perm.tolist()])
    assert torch.equal(perm_res.labels, full.labels[perm])
    assert _inertia_equal(perm_res.inertia, full.inertia[perm], k[perm])
    assert torch.allclose(perm_res.centers, full.centers[perm])


@pytest.mark.parametrize("model_fn", PRIMARY_MODELS)
def test_solo_cloud_matches_batch(model_fn):
    x, k, _ = get_data()
    ids = list(range(x.size(0)))
    model = model_fn(k.max().item())
    full = model(x, k=k, ids=ids)
    for i in range(x.size(0)):
        solo = model(x[i : i + 1], k=k[i : i + 1], ids=[ids[i]])
        assert torch.equal(solo.labels[0], full.labels[i])
        kk = int(k[i])
        assert torch.allclose(
            _valid_inertia(solo.inertia, k[i : i + 1])[0],
            _valid_inertia(full.inertia[i : i + 1], k[i : i + 1])[0],
        )
        assert torch.allclose(solo.centers[0][:kk], full.centers[i][:kk])


@pytest.mark.parametrize("model_fn", PRIMARY_MODELS)
def test_split_batches_match(model_fn):
    x, k, _ = get_data()
    ids = list(range(x.size(0)))
    model = model_fn(k.max().item())
    full = model(x, k=k, ids=ids)
    h = x.size(0) // 2
    r1 = model(x[:h], k=k[:h], ids=ids[:h])
    r2 = model(x[h:], k=k[h:], ids=ids[h:])
    assert torch.equal(torch.cat([r1.labels, r2.labels]), full.labels)
    assert _inertia_equal(
        torch.cat([r1.inertia, r2.inertia]), full.inertia, k
    )


@pytest.mark.parametrize(
    "init_method", ["rnd", "k-means++", "ckm++", "topk"]
)
def test_constrained_identity_replay(init_method):
    x, k, w = get_data()
    ids = list(range(x.size(0)))
    num_init = 1 if init_method == "topk" else 3
    model = ConstrainedKMeans(
        init_method=init_method,
        num_init=num_init,
        n_clusters=k.max().item(),
        seed=123,
        verbose=False,
        n_priority_trials_before_fall_back=20,
        raise_infeasible=False,
    )
    full = model(x, k=k, ids=ids, weights=w)
    perm = torch.randperm(x.size(0))
    perm_res = model(
        x[perm], k=k[perm], ids=[ids[i] for i in perm.tolist()], weights=w[perm]
    )
    assert torch.equal(perm_res.labels, full.labels[perm])
    assert torch.allclose(perm_res.inertia, full.inertia[perm])


@pytest.mark.parametrize("model_fn", PRIMARY_MODELS)
def test_global_rng_untouched(model_fn):
    x, k, _ = get_data()
    ids = list(range(x.size(0)))
    model = model_fn(k.max().item())
    torch.manual_seed(7)
    state = torch.get_rng_state().clone()
    model(x, k=k, ids=ids)
    assert torch.equal(state, torch.get_rng_state())


def test_legacy_calls_unchanged():
    x, k, _ = get_data()
    model = KMeans(
        init_method="rnd",
        num_init=4,
        n_clusters=k.max().item(),
        seed=123,
        verbose=False,
    )
    # without ids the previous batch-wide behavior is kept (deterministic seed)
    r1 = model(x, k=k)
    r2 = model(x, k=k)
    assert torch.equal(r1.labels, r2.labels)
    assert torch.allclose(r1.inertia, r2.inertia)


def test_identity_sampling_law_is_preserved():
    """The identity must only key the stream, not change the init law."""
    n, d = 20, 2
    x = torch.randn(1, n, d)
    model = KMeans(init_method="rnd", num_init=1, n_clusters=2, seed=0, verbose=False)
    counts = torch.zeros(n)
    trials = 2000
    for i in range(trials):
        key = model._identity_key(i)
        gen = model._cloud_generators([key], x.device)[0]
        idx = torch.multinomial(
            torch.full((n,), 1 / n), num_samples=1, replacement=False, generator=gen
        )
        counts[idx.item()] += 1
    expected = trials / n
    # chi^2 goodness of fit for a uniform distribution
    chi2 = ((counts - expected) ** 2 / expected).sum().item()
    assert chi2 < 43.8  # ~99.9% critical value for df = n - 1 = 19


def test_kmeans_plus_first_center_is_uniform():
    """k-means++ still selects the first center uniformly at random."""
    # point 0 far from a tight cluster of the rest: the first center hits the
    # tight cluster with probability (n-1)/n, the far point with 1/n
    n, d = 11, 2
    x = torch.zeros(1, n, d)
    x[0, 1:] = torch.randn(n - 1, d) * 0.01
    x[0, 0] = 100.0
    model = KMeans(
        init_method="k-means++", num_init=1, n_clusters=2, seed=0, verbose=False
    )
    far = 0
    trials = 2000
    for i in range(trials):
        key = model._identity_key(i)
        centers = model._init_plus_ids(
            x, torch.tensor([2]), 2, [key]
        )[0, 0]
        if torch.allclose(centers[0], x[0, 0]):
            far += 1
    assert abs(far / trials - 1 / n) < 0.03


def test_ids_aliases_and_validation():
    x, k, _ = get_data()
    ids = list(range(x.size(0)))
    model = KMeans(
        init_method="k-means++", num_init=3, n_clusters=k.max().item(), seed=123,
        verbose=False,
    )
    a = model(x, k=k, ids=ids)
    b = model(x, k=k, sample_ids=ids)
    c = model(x, k=k, cloud_ids=ids)
    assert torch.equal(a.labels, b.labels)
    assert torch.equal(a.labels, c.labels)
    # ambiguous / malformed identities raise
    with pytest.raises(ValueError):
        model(x, k=k, ids=ids, sample_ids=ids)
    with pytest.raises(ValueError):
        model(x, k=k, ids=ids[:-1])
    with pytest.raises(TypeError):
        model(x, k=k, ids="not-a-sequence-of-ids")


def test_ids_tensor_and_types():
    x, k, _ = get_data(bs=4)
    model = KMeans(
        init_method="rnd", num_init=2, n_clusters=k.max().item(), seed=123,
        verbose=False,
    )
    as_int = model(x, k=k, ids=torch.arange(4))
    as_list = model(x, k=k, ids=[0, 1, 2, 3])
    as_np = model(x, k=k, ids=[np.int64(i) for i in range(4)])
    assert torch.equal(as_int.labels, as_list.labels)
    assert torch.equal(as_int.labels, as_np.labels)
    # different identity namespaces are distinct
    as_str = model(x, k=k, ids=[str(i) for i in range(4)])
    assert not torch.equal(as_int.labels, as_str.labels)
