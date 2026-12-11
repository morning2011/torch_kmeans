#
from typing import NamedTuple, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from ..utils.distances import BaseDistance, LpDistance

__all__ = ["KNN"]


class KNeighbors(NamedTuple):
    """Named and typed result tuple for KNN search

    - distances: distance/similarity to each returned candidate, ranked best first
    - indices: index (position in the input point cloud) of each candidate
    - x_org: original input x (never modified by the search)
    - x_norm: normalized x which was used for the neighbor search
    - k: number of candidates returned for each sample

    """

    distances: Tensor
    indices: Tensor
    x_org: Tensor
    x_norm: Tensor
    k: int


class KNN(nn.Module):
    """
    Implements k nearest neighbors in terms of
    pytorch tensor operations which can be run on GPU.
    Supports mini-batches of instances.

    Args:
        k: number of neighbors to consider
        distance: batched distance evaluator (default: LpDistance).
        p_norm: norm for lp distance (default: 2).
        normalize: String id of method to use to normalize input.
                        one of ['mean', 'minmax', 'unit'].
                        None to disable normalization. (default: None).

    """

    NORM_METHODS = ["mean", "minmax", "unit"]

    def __init__(
        self,
        k: int,
        distance: BaseDistance = LpDistance,
        p_norm: int = 2,
        normalize: Optional[Union[str, bool]] = None,
        **kwargs,
    ):
        super(KNN, self).__init__()
        self.k = k
        self.p_norm = p_norm
        self.normalize = normalize
        self._check_params()

        self.distance = distance(p=p_norm, **kwargs)
        self.eps = None

    def _check_params(self):
        if not isinstance(self.k, int) or self.k <= 0:
            raise ValueError(f"k should be int > 0, but got {self.k}.")
        if self.p_norm <= 0:
            raise ValueError(f"p_norm should be > 0, but got {self.p_norm}.")
        if isinstance(self.normalize, bool):
            if self.normalize:
                self.normalize = "mean"
            else:
                self.normalize = None
        if self.normalize is not None and self.normalize not in self.NORM_METHODS:
            raise ValueError(
                f"unknown <normalize> method: {self.normalize}. "
                f"Please choose one of {self.NORM_METHODS}"
            )

    def _check_x(self, x) -> Tensor:
        """Check and (re-)format input samples x."""
        if not isinstance(x, Tensor):
            raise TypeError(f"x has to be a torch.Tensor but got {type(x)}.")
        shp = x.shape
        if len(shp) < 3:
            raise ValueError(
                f"input <x> should be at least of shape (BS, N, D) "
                f"with batch size BS, number of points N "
                f"and number of dimensions D but got {shp}."
            )
        elif len(shp) > 3:
            x = x.squeeze()
            x = self._check_x(x)
        self.eps = torch.finfo(x.dtype).eps
        return x

    def _check_k(
        self, k, dims: Optional[Tuple] = None, same_source: bool = True
    ) -> int:
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"k should be > 0, but got {k}.")
        if dims is not None:
            n = dims[1]
            # If query and reference are the same cloud the query's own
            # row is removed by identity, leaving at most n - 1 other
            # candidates. Otherwise all n points are selectable.
            max_k = n - 1 if same_source else n
            if k > max_k:
                if same_source:
                    raise ValueError(
                        f"k should be smaller than number of samples {n} "
                        f"because the query itself is excluded "
                        f"but got k={k}."
                    )
                raise ValueError(
                    f"k should not exceed number of samples {n} "
                    f"but got k={k}."
                )
        return k

    @torch.no_grad()
    def forward(
        self, x: Tensor, k: Optional[int] = None, same_source: bool = True
    ) -> KNeighbors:
        """torch.nn like forward pass.

        Args:
            x: input features/coordinates (BS, N, D)
            k: optional number of neighbors to use. Defaults to ``self.k``.
            same_source: whether ``x`` is both the query and the reference
                cloud (default: True). When True, each query point's own
                entry is removed *by sample identity* (its input index) and
                exactly ``k`` other points are returned. When False, the
                raw ranked top-``k`` candidates of the full matrix are
                returned without removing the diagonal entry.

        Returns:
            KNeighbors tuple: ``distances`` and ``indices`` have shape
            ``(BS, N, k)``, every query point receives exactly ``k``
            candidates, and ``k`` is the requested neighbor count.

        """
        x = self._check_x(x)
        # _normalize is out-of-place, so x stays the untouched original
        # coordinates and x_org aliases the caller's tensor.
        x_org = x
        k = self.k if k is None else k
        exclude_self = bool(same_source)
        k = self._check_k(k, x.shape, same_source=exclude_self)

        # normalize input without mutating the original coordinates
        if self.normalize is not None:
            x_norm = self._normalize(x, self.normalize, self.eps)
        else:
            x_norm = x

        # The distance module owns the metric and its ranking direction:
        # small values are best for Lp distances (is_inverted=False) while
        # large values are best for dot/cosine similarities
        # (is_inverted=True). A stable sort makes equal-score candidates
        # keep their input-position order.
        mat = self.distance(x_norm, x_norm)
        _, sorted_indices = mat.sort(
            dim=-1, stable=True, descending=self.distance.is_inverted
        )

        if exclude_self:
            indices = self._select_without_self(sorted_indices, k)
        else:
            indices = sorted_indices[..., :k]

        # Read the returned values straight from the metric matrix so the
        # indices and distances always describe the exact same entries.
        distances = torch.gather(mat, dim=-1, index=indices)

        return KNeighbors(
            distances=distances,
            indices=indices,
            x_org=x_org,
            x_norm=x_norm,
            k=k,
        )

    @staticmethod
    def _select_without_self(sorted_indices: Tensor, k: int) -> Tensor:
        """Select the top ``k`` ranked candidates per query while skipping
        the query's own position.

        Self is determined by *sample identity*: for query row ``i`` the
        candidate whose original column index equals ``i`` is the query
        itself, no matter which rank the metric assigns to it (this matters
        when scores tie or a metric maps distinct points to equal values).

        Args:
            sorted_indices: ``(BS, N, N)`` stable-sorted original column
                indices, best candidates first.
            k: number of non-self candidates to return (``1 <= k < N``).

        Returns:
            ``(BS, N, k)`` selected original column indices in ranked
            order with stable tie ordering preserved.
        """
        n = sorted_indices.size(1)
        device = sorted_indices.device
        identity = torch.arange(n, device=device, dtype=sorted_indices.dtype)
        # rank (position along the sorted axis) of each query's own column
        self_rank = (sorted_indices == identity.view(1, n, 1)).long().argmax(
            dim=-1
        )  # (BS, N)
        slots = torch.arange(k, device=device, dtype=torch.long).view(1, 1, k)
        # Output slot j maps to sorted rank j; once the self rank is
        # passed, shift by one to skip the self entry.
        mapped_ranks = slots + (slots >= self_rank.unsqueeze(-1)).long()
        return torch.gather(sorted_indices, dim=-1, index=mapped_ranks)

    @staticmethod
    def _normalize(x: Tensor, normalize: str, eps: float = 1e-8) -> Tensor:
        """Normalize input samples x according to the specified method.

        The input tensor is never modified; a new tensor is returned.

        - mean: subtract the per-cloud feature mean (over points).
        - minmax: per-point min-max scaling of its features to [0, 1].
        - unit: normalize each point to unit L2 norm (zero entries are
          replaced by ``eps`` before normalization).

        """
        if normalize == "mean":
            return x - x.mean(dim=1, keepdim=True)
        if normalize == "minmax":
            x_min = x.min(dim=-1, keepdim=True).values
            x_max = x.max(dim=-1, keepdim=True).values
            return (x - x_min) / (x_max - x_min)
        if normalize == "unit":
            z_msk = x == 0
            x = x.clone()
            x[z_msk] = eps
            norms = torch.norm(x, p=2, dim=-1, keepdim=True)
            return x / norms
        raise ValueError(f"unknown normalization type {normalize}.")

    def fit(self, x: Tensor, k: Optional[int] = None, **kwargs) -> KNeighbors:
        """Compute k nearest neighbors for each sample.

        Args:
            x: input features/coordinates (BS, N, D)
            k: optional number of neighbors to use
            **kwargs: additional kwargs for fitting procedure

        Returns:
            KNeighbors tuple

        """
        return self(x, k=k, **kwargs)
