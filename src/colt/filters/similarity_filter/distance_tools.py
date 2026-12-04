# MIT License
#
# Copyright (c) 2026 ETEGENT TECHNOLOGIES, LTD.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject
# to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

from functools import partial

import numpy as np
import torch
import typing_extensions as tp
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import cdist
from sklearn.base import TransformerMixin

if tp.TYPE_CHECKING:
    from colt.data import Dataset

ArrayFAxTP = tp.Annotated[NDArray, tp.Literal["NUM_FAs", "NUM_TPs"]]
ArrayFAx1 = tp.Annotated[NDArray, tp.Literal["NUM_FAs", 1]]
T = tp.TypeVar("T", np.ndarray, torch.Tensor)


class DatasetEmbeddingPreprocessingFn(tp.Protocol):
    """Interface implemented by embedding pre-processing functions used by :class:`SimilarityFilter`."""

    def __call__(
        self,
        dataset: Dataset,
        X: T,
    ) -> T:
        """Call the pre-processing function.

        Args:
            dataset: The dataset the embeddings were produced from.
            X: The embedding(s) to pre-process.

        Returns:
            Processed embeddings.
        """
        ...


def embedding_preprocessor(preprocessor: TransformerMixin) -> DatasetEmbeddingPreprocessingFn:
    """Wrapper around methods to pre-process similarity filter embeddings.

    Args:
        preprocessor: Instance of :class:`sklearn.base.TransformerMixin`.

    Returns:
        A callable that accepts a dataset and embeddings and returns processed embeddings.
    """

    def _inner(dataset, X: T) -> T:
        if isinstance(X, torch.Tensor):
            device = X.device
            return torch.from_numpy(preprocessor.fit_transform(X.cpu().numpy())).to(device)

        return preprocessor.fit_transform(X)

    return _inner


class DatasetEmbeddingDistanceFn(tp.Protocol):
    """Interface implemented by embedding distance functions used by :class:`SimilarityFilter`."""

    def __call__(
        self,
        dataset: Dataset,
        X1: T,
        X2: T,
    ) -> T:
        """Call the distance function.

        Args:
            dataset: The dataset the embeddings were produced from.
            X1: One set of embedding(s).
            X2: The other set.

        Returns:
            A matrix of distances.
        """
        ...


def embedding_dist(
    dist_fn: tp.Callable,
    mode: tp.Literal["min", "max"] = "min",
    expects_tensors: bool = False,
    **kwargs,
) -> DatasetEmbeddingDistanceFn:
    """Get a wrapper around a distance function for use with :class:`SimilarityFilter` embeddings.

    Args:
        dist_fn: A function that accepts two embedding arrays and returns a distance matrix.
        mode: Whether smaller "min" or larger "max" distances represent closer embeddings.
        expects_tensors: Flag to indicate if the distance function should operate on tensors.
            If False, tensors will still be provided if the function is from the `torch` module.
        **kwargs: Keyword arguments to pass to `dist_fn`.

    Returns:
        A callable that accepts a dataset, tp embeddings, and fp embeddings and returns distances.
    """
    is_torch = expects_tensors or dist_fn.__module__.split(".")[0] == "torch"

    dist = partial(dist_fn, **kwargs)

    def _min_inner(dataset, X1: T, X2: T) -> T:
        if is_torch:
            if isinstance(X1, np.ndarray):
                return dist(torch.from_numpy(X1), torch.from_numpy(X2)).cpu().numpy()

            return dist(X1, X2)

        if isinstance(X1, torch.Tensor):
            device = X1.device
            return torch.from_numpy(dist(X1.cpu().numpy(), X2.cpu().numpy())).to(device)

        return dist(X1, X2)

    def _max_inner(dataset, X1: T, X2: T) -> T:
        if is_torch:
            if isinstance(X1, np.ndarray):
                return dist(torch.from_numpy(X1), torch.from_numpy(X2)).cpu().numpy() * -1

            return dist(X1, X2) * -1

        if isinstance(X1, torch.Tensor):
            device = X1.device
            return torch.from_numpy(dist(X1.cpu().numpy(), X2.cpu().numpy())).to(device) * -1

        return dist(X1, X2) * -1

    if mode == "min":
        return _min_inner

    return _max_inner


class DatasetEmbeddingDistanceAggregationFn(tp.Protocol):
    """Interface implemented by embedding distance aggregation functions used by :class:`SimilarityFilter`."""

    def __call__(
        self,
        dataset: Dataset,
        X: T,
        dim: int,
    ) -> T:
        """Call the distance function.

        Args:
            dataset: The dataset the embedding distances were produced from.
            X: The distances.
            dim: The dimension to perform aggregation on.

        Returns:
            Aggregated distances.
        """


def embedding_distance_aggregation(
    agg_fn: tp.Callable, expects_tensors: bool = False, **kwargs
) -> DatasetEmbeddingDistanceAggregationFn:
    """Get a wrapper around a function to aggregate :class:`SimilarityFilter` embedding distances.

    Args:
        agg_fn: A function that accepts a distance matrix and aggregates the distances.
        expects_tensors: Flag to indicate if the aggregation function should operate on tensors.
                    If False, tensors will still be provided if the function is from the `torch` module.
        **kwargs: Keyword arguments to pass to `agg_fn`.

    Returns:
        A callable that accepts a dataset and two distance arrays (N, M) and returns aggregated distances (N, 1).
    """
    is_torch = expects_tensors or agg_fn.__module__.split(".")[0] in ("torch", "colt")

    if is_torch:
        kwargs.update({"dim": 1})
    else:
        kwargs.update({"axis": 1})

    agg = partial(agg_fn, **kwargs)

    def _inner(dataset, X: T) -> T:
        if is_torch:
            if isinstance(X, np.ndarray):
                X_inner = torch.from_numpy(X)
                return agg(X_inner)[0].cpu().numpy()  # Torch returns (values, indices)

            return agg(X)[0]

        if isinstance(X, torch.Tensor):
            device = X.device
            X_inner = X.cpu().numpy()
            return torch.from_numpy(agg(X_inner)).to(device)

        return agg(X)

    return _inner


### Distance Metrics
def torch_l2_dist(fa_embed: ArrayLike, tp_embed: ArrayLike) -> ArrayFAxTP:
    """Get torch computed L2 distance matrix."""
    return torch.cdist(fa_embed, tp_embed, p=2).detach().cpu().numpy()


def torch_cosine_distance_pairwise(ds, fa_embed: ArrayLike, tp_embed: ArrayLike) -> ArrayFAxTP:
    """Get torch computed cosine distance matrix for every FA and TP pair.

    Referenced implementation in: https://runebook.dev/en/docs/pytorch/generated/torch.nn.cosinesimilarity
    """
    normalize = torch.nn.functional.normalize
    return 1 - normalize(fa_embed, p=2, dim=1) @ normalize(tp_embed, p=2, dim=1).T


def scipy_dist(fa_embed: ArrayLike, tp_embed: ArrayLike, metric: str) -> ArrayFAxTP:
    """Get scipy computed distance matrix. See scipy.cidst for metric options."""
    return cdist(fa_embed, tp_embed, metric=metric)


scipy_l2_dist = partial(scipy_dist, metric="euclidean")


### Aggregation Methods
def get_min_dist(fa_tp_distances: ArrayFAxTP, dim: int = 1) -> ArrayFAx1:
    """Get the min distance for each FA."""
    return fa_tp_distances.min(axis=dim)


### Normalization Methods
def min_max_norm(FA_TP_dists: ArrayFAx1) -> ArrayFAx1:
    """Apply min-max normalization to distances so they lie from 0 to 1."""
    return 1 - (FA_TP_dists - FA_TP_dists.min()) / (FA_TP_dists.max() - FA_TP_dists.min())


def no_norm(FA_TP_dists: ArrayFAx1) -> ArrayFAx1:
    """Flip distances but apply no normalization.

    Flip the distances so that smaller distances = higher drop probability
    """
    return 1 - FA_TP_dists


def kNN(X: torch.Tensor, k: int, dim: int = 1) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Get the distance of the kth nearest neighbor for each row in distance matrix `X`.

    Args:
        X: Matrix of distances of shape (N, M).
        k: The nearest neighbor whose distance will be used.
        dim: Dimension to compute along.

    Returns:
        Tuple of distances (N, 1) tensor and their indices.
    """
    topk, _ = torch.topk(X, k, dim, largest=False)
    return topk[:, -1], _


def average_kNN(X: torch.Tensor, k: int, dim: int = 1) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Get the average distance of the first through kth nearest neighbors for each row in distance matrix `X`.

    Args:
        X: Matrix of distances of shape (N, M).
        k: The nearest neighbor whose distance will be used.
        dim: Dimension to compute along.

    Returns:
        Tuple of distances (N, 1) tensor and their indices..
    """
    topk, _ = torch.topk(X, k, dim, largest=False)
    return topk.mean(dim), _


def softmin(X: torch.Tensor, dim: int = 1) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Get the softmin of the distances for each row in distance matrix `X`.

    Args:
        X: Matrix of distances of shape (N, M).
        dim: Dimension to compute along.

    Returns:
        Tuple of distances (N, 1) tensor and an empty tensor
    """
    sm = torch.nn.functional.softmin(X, dim)
    return torch.sum(sm.mul_(X), dim=dim), torch.tensor([])


def chi_squared_norm(FA_TP_dists: ArrayFAx1, df: int) -> ArrayFAx1:
    """Convert Mahalanobis distances into probabilities between [0,1] using Chi Squared Cdf.

    Args:
        FA_TP_dists: An array of false alarms distances to true positives.
        df: degrees of freedom for which the number of ind. variables to be summed.

    Returns:
        Distances as probabilities.
    """
    from scipy.stats import chi2

    prob = 1 - chi2.cdf(FA_TP_dists, df)  # the prob that a chi sq variable is > mahalanobis distance
    return prob
