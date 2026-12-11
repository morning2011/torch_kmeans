#
"""Contract tests for the fixed batch point-cloud KNN query.

These tests pin down the behaviour required by task/416:

- every query point receives exactly the requested number of candidates;
- the self inclusion/exclusion rule is applied by sample identity;
- indices, distances and the returned ``k`` describe the same result;
- every distance metric and normalization keeps its ranking meaning;
- ties are resolved stably by input position;
- batch splitting / batch permutation do not change per-point results;
- the original coordinates are never modified;
- every legal neighbor count is queryable.
"""

from typing import Optional

import pytest
import torch

import torch_kmeans
from torch_kmeans import CosineSimilarity, DotProductSimilarity, LpDistance
from torch_kmeans.clustering import KNN


# ---------------------------------------------------------------------------
# helpers / independent oracle
# ---------------------------------------------------------------------------


def apply_knn_normalize(x: torch.Tensor, normalize: Optional[str], eps: float):
    """Independent re-implementation of the KNN-level normalizations."""
    if normalize is None:
        return x
    if normalize == "mean":
        return x - x.mean(dim=1, keepdim=True)
    if normalize == "minmax":
        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        return (x - x_min) / (x_max - x_min)
    if normalize == "unit":
        y = x.clone()
        y[y == 0] = eps
        return y / torch.norm(y, p=2, dim=-1, keepdim=True)
    raise ValueError(normalize)


def oracle_select(
    x: torch.Tensor,
    k: int,
    same_source: bool,
    distance_cls,
    normalize: Optional[str] = None,
    p_norm: int = 2,
    distance_kwargs: Optional[dict] = None,
):
    """Reference selection via an explicit per-row stable ranking.

    The metric matrix is produced with the same distance class/settings as
    the model (the metric semantics are under test, not re-implemented),
    but candidate ordering and the self rule are computed independently
    with plain Python sorting keyed by ``(score, input_position)``.
    """
    distance_kwargs = distance_kwargs or {}
    eps = torch.finfo(x.dtype).eps
    x_norm = apply_knn_normalize(x, normalize, eps)
    distance = distance_cls(p=p_norm, **distance_kwargs)
    mat = distance(x_norm, x_norm)
    inverted = bool(distance.is_inverted)

    bs, n, _ = mat.shape
    expected_idx = torch.empty((bs, n, k), dtype=torch.long)
    for b in range(bs):
        for i in range(n):
            ranked = []
            for j in range(n):
                score = float(mat[b, i, j].item())
                rank_key = -score if inverted else score
                ranked.append((rank_key, j))
            ranked.sort(key=lambda item: (item[0], item[1]))
            cols = [j for _, j in ranked]
            if same_source:
                cols = [j for j in cols if j != i]
            selected = cols[:k]
            assert len(selected) == k
            expected_idx[b, i, :] = torch.tensor(selected, dtype=torch.long)
    return mat, expected_idx


def random_clouds(bs=3, n=12, d=4, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(bs, n, d, generator=g, dtype=dtype)


# ---------------------------------------------------------------------------
# API / export / shape consistency
# ---------------------------------------------------------------------------


def test_top_level_knn_export():
    assert hasattr(torch_kmeans, "KNN")
    assert torch_kmeans.KNN is KNN


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_every_point_gets_exactly_k_candidates(k):
    x = random_clouds(bs=2, n=5, d=3, seed=1)
    model = KNN(k=k)
    res = model(x)  # k taken from constructor, default same_source=True
    assert res.indices.shape == (2, 5, k)
    assert res.distances.shape == (2, 5, k)
    assert isinstance(res.k, int)
    assert res.k == k
    # indices are unique within each row and distances pair exactly
    mat = model.distance(res.x_norm, res.x_norm)
    paired = torch.gather(mat, dim=-1, index=res.indices)
    assert torch.equal(res.distances, paired)
    for b in range(2):
        for i in range(5):
            assert len(set(res.indices[b, i].tolist())) == k


@pytest.mark.parametrize("call_k", [1, 2, 4])
def test_call_k_overrides_constructor_k_and_k_field_matches(call_k):
    x = random_clouds(bs=1, n=6, d=2, seed=2)
    model = KNN(k=3)
    res = model(x, k=call_k)
    assert res.indices.shape[-1] == call_k
    assert res.distances.shape[-1] == call_k
    assert res.k == call_k


def test_headline_k1_returns_single_neighbor_without_self():
    # the original report: k=1 used to return two indices and self leaks
    x = torch.tensor([[[0.0, 0.0], [3.0, 0.0], [7.0, 0.0]]])
    res = KNN(k=1, distance=LpDistance, normalize_embeddings=False)(x, k=1)
    assert res.indices.shape == (1, 3, 1)
    assert res.k == 1
    assert res.indices.tolist() == [[[1], [0], [1]]]
    assert torch.allclose(res.distances, torch.tensor([[[3.0], [3.0], [4.0]]]))
    self_pos = torch.arange(3).view(1, 3, 1)
    assert not (res.indices == self_pos).any()


# ---------------------------------------------------------------------------
# identity based self rule + stable tie breaking
# ---------------------------------------------------------------------------


def test_self_excluded_by_identity_under_ties():
    # two identical points at index 1 and 2; the rank-0 positional skip
    # of the old implementation would drop the wrong point / keep self.
    x = torch.tensor([[[0.0], [1.0], [1.0], [2.0]]])  # (1, 4, 1)
    model = KNN(k=2, distance=LpDistance, normalize_embeddings=False)
    res = model(x, k=2, same_source=True)

    assert res.indices.tolist() == [[[1, 2], [2, 0], [1, 0], [1, 2]]]
    assert torch.allclose(
        res.distances,
        torch.tensor([[[1.0, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]]]),
    )
    # no query point is its own candidate
    assert not (res.indices == torch.arange(4).view(1, 4, 1)).any()


def test_ties_stable_by_input_position_include_mode():
    x = torch.tensor([[[0.0], [1.0], [1.0], [2.0]]])
    res = KNN(k=2, distance=LpDistance, normalize_embeddings=False)(
        x, k=2, same_source=False
    )
    # stable ascending order of (distance, column): self stays a regular
    # candidate and equal scores keep ascending input positions.
    assert res.indices.tolist() == [[[0, 1], [1, 2], [1, 2], [3, 1]]]


def test_duplicate_cloud_all_identical_points():
    x = torch.zeros(1, 5, 2)
    model = KNN(k=3, distance=LpDistance, normalize_embeddings=False)
    excl = model(x, k=3, same_source=True)
    assert excl.indices.shape == (1, 5, 3)
    for i in range(5):
        cols = excl.indices[0, i].tolist()
        assert i not in cols  # identity exclusion even with all ties
        # stable tie order => the three smallest column ids != i
        expected = [j for j in range(5) if j != i][:3]
        assert cols == expected
    incl = model(x, k=4, same_source=False)
    for i in range(5):
        # stable top-4 of an all-tie row are columns [0,1,2,3]
        assert incl.indices[0, i].tolist() == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# metrics + normalizations keep their ranking meaning
# ---------------------------------------------------------------------------


METRIC_CASES = [
    (LpDistance, 2, None, {"normalize_embeddings": False}),
    (LpDistance, 1, None, {"normalize_embeddings": False}),
    (LpDistance, 2, None, {}),  # default Lp: embeddings are Lp-normalized
    (DotProductSimilarity, 2, None, {"normalize_embeddings": False}),
    (DotProductSimilarity, 2, None, {}),
    (CosineSimilarity, 2, None, {}),
]

NORM_CASES = [None, "mean", "minmax", "unit"]


@pytest.mark.parametrize("normalize", NORM_CASES)
@pytest.mark.parametrize(
    "cls,p_norm,_,kw",
    METRIC_CASES,
    ids=[
        "lp2-raw",
        "lp1-raw",
        "lp2-default-norm-emb",
        "dot-raw",
        "dot-default-norm-emb",
        "cosine",
    ],
)
@pytest.mark.parametrize("k,same_source", [(1, True), (3, True), (6, True), (7, False)])
def test_metrics_and_normalizations_match_independent_oracle(
    cls, p_norm, _, kw, normalize, k, same_source
):
    x = random_clouds(bs=2, n=8, d=3, seed=11)
    if same_source and k >= 8:
        pytest.skip("exclude-self mode only supports k < N")
    model = KNN(
        k=k, distance=cls, p_norm=p_norm, normalize=normalize, **kw
    )
    res = model(x, k=k, same_source=same_source)
    mat, expected_idx = oracle_select(
        x, k, same_source, cls, normalize=normalize, p_norm=p_norm,
        distance_kwargs=kw,
    )
    assert torch.equal(res.indices, expected_idx)
    assert torch.equal(res.distances, torch.gather(mat, -1, expected_idx))

    # returned ranking must follow the metric's direction
    diffs = res.distances.diff(dim=-1)
    if model.distance.is_inverted:
        assert (diffs <= 1e-5).all()  # similarities non-increasing
    else:
        assert (diffs >= -1e-5).all()  # distances non-decreasing


def test_plain_euclidean_matches_cdist_reference():
    x = random_clouds(bs=4, n=10, d=5, seed=23, dtype=torch.float64)
    k = 4
    res = KNN(
        k=k, distance=LpDistance, p_norm=2, normalize_embeddings=False
    )(x, k=k, same_source=True)
    ref = torch.cdist(x, x, p=2)
    for b in range(4):
        for i in range(10):
            row = ref[b, i].clone()
            row[i] = float("inf")  # identity self exclusion
            exp = torch.argsort(row, stable=True)[:k]
            assert res.indices[b, i].tolist() == exp.tolist()
            assert torch.allclose(
                res.distances[b, i], ref[b, i, exp], atol=1e-12
            )


# ---------------------------------------------------------------------------
# batch independence / permutation / splitting
# ---------------------------------------------------------------------------


def test_batch_results_independent_and_permutation_invariant():
    g = torch.Generator().manual_seed(31)
    x = torch.randn(3, 7, 4, generator=g)
    model = KNN(k=2, distance=LpDistance, normalize_embeddings=False)

    full = model(x, k=2, same_source=True)
    solo = [model(x[b : b + 1], k=2, same_source=True) for b in range(3)]
    split_idx = torch.cat([r.indices for r in solo], dim=0)
    split_dist = torch.cat([r.distances for r in solo], dim=0)
    assert torch.equal(full.indices, split_idx)
    assert torch.equal(full.distances, split_dist)
    for b in range(3):
        assert torch.equal(full.indices[b], solo[b].indices[0])
        assert torch.equal(full.distances[b], solo[b].distances[0])

    perm = torch.tensor([2, 0, 1])
    swapped = model(x[perm], k=2, same_source=True)
    assert torch.equal(swapped.indices, full.indices[perm])
    assert torch.equal(swapped.distances, full.distances[perm])


def test_batch_with_cross_batch_close_points_has_no_leakage():
    # batch 0 has a point near a batch-1 point but far from its own cloud
    x = torch.tensor(
        [
            [[0.0, 0.0], [100.0, 0.0], [101.0, 0.0]],
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        ]
    )
    res = KNN(k=1, distance=LpDistance, normalize_embeddings=False)(
        x, k=1, same_source=True
    )
    # batch 0: query 0 -> its nearest other is index 1 (dist 100 vs 101);
    # the cross-batch point at (0,0) in batch 1 is not visible.
    assert res.indices[0].tolist() == [[1], [2], [1]]
    # batch 1 results identical to a solo call
    solo_b1 = KNN(k=1, distance=LpDistance, normalize_embeddings=False)(
        x[1:2], k=1, same_source=True
    )
    assert torch.equal(res.indices[1], solo_b1.indices[0])


# ---------------------------------------------------------------------------
# original coordinates preserved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("normalize", [None, "mean", "minmax", "unit", True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_original_coordinates_unchanged(normalize, dtype):
    x = random_clouds(bs=2, n=6, d=3, seed=41, dtype=dtype)
    x_before = x.clone()
    model = KNN(k=2, normalize=normalize)
    res = model(x, k=2)
    assert torch.equal(x, x_before)  # caller tensor untouched
    assert res.x_org is x  # x_org is the original tensor
    assert torch.equal(res.x_org, x_before)
    if normalize is None or normalize is False:
        assert res.x_norm is x
    else:
        assert res.x_norm is not x
        assert res.x_norm.shape == x.shape
    # a second pass must not accumulate any in-place mutation
    _ = model(x, k=2)
    assert torch.equal(x, x_before)


# ---------------------------------------------------------------------------
# legal k range / validation / determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_all_legal_k_exclude_self(k):
    x = random_clouds(bs=1, n=5, d=2, seed=51)
    res = KNN(k=k)(x, k=k, same_source=True)
    assert res.indices.shape[-1] == k


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_all_legal_k_include_self(k):
    x = random_clouds(bs=1, n=5, d=2, seed=52)
    res = KNN(k=k, distance=LpDistance, normalize_embeddings=False)(
        x, k=k, same_source=False
    )
    assert res.indices.shape[-1] == k


def test_k_out_of_range_raises():
    x = random_clouds(bs=1, n=5, d=2, seed=53)
    model = KNN(k=1)
    with pytest.raises(ValueError):
        model(x, k=5, same_source=True)  # n == k with self excluded
    with pytest.raises(ValueError):
        model(x, k=6, same_source=False)  # more candidates than points
    with pytest.raises(ValueError):
        model(x, k=0)
    with pytest.raises(ValueError):
        model(x, k=-2)
    with pytest.raises(ValueError):
        KNN(k=5)(x)  # constructor k used with default exclude rule
    with pytest.raises(ValueError):
        KNN(k=0)
    with pytest.raises(ValueError):
        KNN(k=-1)


def test_input_type_and_shape_checks():
    x = random_clouds(bs=1, n=4, d=2, seed=54)
    model = KNN(k=2)
    with pytest.raises(TypeError):
        model(x.numpy())
    with pytest.raises(ValueError):
        model(x[0])  # 2D instead of (BS, N, D)
    with pytest.raises(ValueError):
        model(x, k=torch.tensor([2]))  # non-int k


def test_repeated_calls_are_deterministic():
    x = random_clouds(bs=2, n=9, d=3, seed=55)
    model = KNN(k=3, normalize="mean")
    r1 = model(x)
    r2 = model(x)
    assert torch.equal(r1.indices, r2.indices)
    assert torch.equal(r1.distances, r2.distances)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu_oracle():
    x = random_clouds(bs=2, n=16, d=4, seed=56)
    model_cpu = KNN(k=3, distance=LpDistance, normalize_embeddings=False)
    cpu = model_cpu(x, k=3, same_source=True)
    gpu = KNN(k=3, distance=LpDistance, normalize_embeddings=False).to("cuda")(
        x.to("cuda"), k=3, same_source=True
    )
    assert gpu.indices.is_cuda and gpu.distances.is_cuda
    assert torch.equal(cpu.indices, gpu.indices.cpu())
    assert torch.allclose(cpu.distances, gpu.distances.cpu(), atol=1e-5)
