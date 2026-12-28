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
"""Pre-configured SimilarityFilter instances."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
import typing_extensions as tp

from colt.filters.similarity_filter.distance_tools import (
    ArrayFAx1,
    DatasetEmbeddingDistanceAggregationFn,
    DatasetEmbeddingDistanceFn,
)

from . import distance_tools as sim_dist
from .base import SimilarityFilter
from .similarity_algorithms import DistanceToTP, SimilarityAlgorithm

if tp.TYPE_CHECKING:
    from colt.embedding.dataloaders import ChipLoader

__all__ = (
    "BaselineSimilarityFilter",
    "BaselineSimilarityAlgorithm",
    "AblationSimilarityFilter",
    "AblationSimilarityAlgorithm",
)

_baseline_algorithm = DistanceToTP(
    sim_dist.embedding_dist(torch.cdist, p=2),
    sim_dist.embedding_distance_aggregation(sim_dist.get_min_dist),
    sim_dist.min_max_norm,
)


def BaselineSimilarityAlgorithm(
    get_distance: DatasetEmbeddingDistanceFn | None = None,
    get_aggregate: DatasetEmbeddingDistanceAggregationFn | None = None,
    normalize_distances: Callable[[ArrayFAx1], ArrayFAx1] | None = None,
):
    """Alias for the baseline implementation of the SimilarityAlgorithm.

    Settings:
        - torch.cdist L2 distance
        - minimum distance aggregation
        - min-max distance normalization
    """
    algo = copy.deepcopy(_baseline_algorithm)

    if get_distance:
        algo.get_distance = get_distance
    if get_aggregate:
        algo.get_aggregate = get_aggregate
    if normalize_distances:
        algo.normalize_distances = normalize_distances

    return algo


def BaselineSimilarityFilter(
    model: Callable[..., torch.Tensor] | None,
    get_dataloader: ChipLoader | None,
    similarity_algorithm: SimilarityAlgorithm | None = None,
    process_embedding: sim_dist.DatasetEmbeddingPreprocessingFn | None = None,
    log: bool = False,
    **dataloader_kwargs,
):
    """Alias for the baseline implementation of the SimilarityFilter.

    Settings:
        - torch.cdist L2 distance
        - minimum distance aggregation
        - min-max distance normalization
    """
    if similarity_algorithm is None:
        similarity_algorithm = BaselineSimilarityAlgorithm()

    return SimilarityFilter(
        model,
        get_dataloader=get_dataloader,
        similarity_algorithm=similarity_algorithm,
        process_embedding=process_embedding,
        log=log,
        **dataloader_kwargs,
    )


_ablation_similarity_algorithm = DistanceToTP(
    sim_dist.embedding_dist(sim_dist.torch_cosine_distance_pairwise, expects_tensors=True),
    sim_dist.embedding_distance_aggregation(sim_dist.softmin),
    sim_dist.min_max_norm,
)


def AblationSimilarityAlgorithm(
    get_distance: DatasetEmbeddingDistanceFn | None = None,
    get_aggregate: DatasetEmbeddingDistanceAggregationFn | None = None,
    normalize_distances: Callable[[ArrayFAx1], ArrayFAx1] | None = None,
):
    """Alias for the baseline implementation of the SimilarityAlgorithm.

    Settings:
        - torch.cdist L2 distance
        - minimum distance aggregation
        - min-max distance normalization
    """
    algo = copy.deepcopy(_ablation_similarity_algorithm)

    if get_distance:
        algo.get_distance = get_distance
    if get_aggregate:
        algo.get_aggregate = get_aggregate
    if normalize_distances:
        algo.normalize_distances = normalize_distances

    return algo


def AblationSimilarityFilter(
    model: Callable[..., torch.Tensor] | None,
    get_dataloader: ChipLoader | None,
    similarity_algorithm: SimilarityAlgorithm | None = None,
    process_embedding: sim_dist.DatasetEmbeddingPreprocessingFn | None = None,
    log: bool = False,
    **dataloader_kwargs,
):
    """Alias for the optimal SimilarityFilter configuration from the VEIL ablation.

    Settings:
    - Embedding pre-processing w/ PCA(95%)
    - Cosine distance
    - Softmin pooling to aggregate distances
    - Min-max distance normalization
    """
    if similarity_algorithm is None:
        similarity_algorithm = AblationSimilarityAlgorithm()
    if process_embedding is None:
        from sklearn.decomposition import PCA

        process_embedding = sim_dist.embedding_preprocessor(PCA(0.95))

    return SimilarityFilter(
        model,
        get_dataloader,
        similarity_algorithm=similarity_algorithm,
        process_embedding=process_embedding,
        log=log,
        **dataloader_kwargs,
    )
