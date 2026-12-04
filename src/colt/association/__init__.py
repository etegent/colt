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
"""Functionality to associate bounding boxes to each other."""

from __future__ import annotations

from functools import partial

import numpy as np
import typing_extensions as tp
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

if tp.TYPE_CHECKING:
    from colt.data.coco import CocoImage


class AssociationCriteria(tp.Protocol):
    """Method that is used to associate two sets of annotations."""

    def __call__(
        self,
        boxes1: np.ndarray,
        boxes2: np.ndarray,
        image: CocoImage | None = None,
        default_gsd: tp.Sequence[float] | None = None,
    ) -> np.ndarray:  # pyright: ignore[reportReturnType]
        """Associate the annotations.

        Args:
            boxes1: (N, 4) array of bounding boxes in XYWH.
            boxes2: (M, 4) array of bounding boxes in XYWH.
            image: The image the bounding boxes came from. If None, then no image is available.
            default_gsd: Default ground-sample distance if it is not present in `image` (as GSD width; GSD height).
                If None, it is equivalent to 1 unit / pixel.

        Returns:
            (N, M) array of distances between the center pixels of the truth and predictions, in GSD units.
                If `image.acquisition_data.gsd` is None, then no GSD adjustment is applied and the units are in
                pixels.
        """


def associate_euclidian_meters(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    image: CocoImage | None = None,
    default_gsd: tp.Sequence[float] | None = None,
) -> np.ndarray:
    """Associates truth to predictions using Euclidian distance.

    Args:
        boxes1: (N, 4) array of truth boxes in XYWH format.
        boxes2: (M, 4) array of prediction boxes in XYWH format.
        image: `colt.data.coco.CocoImage` of the containing image. Currently used just to read GSD information from
            `image.acquistion_data.gsd`
        default_gsd: GSD to use if the image does not provide it (as GSD width, GSD height).

    Returns:
        (N, M) array of distances between the center pixels of the truth and predictions, in GSD units.
        If `image.acquisition_data.gsd` is None, then no GSD adjustment is applied and the units are in
        pixels.
    """
    if not len(boxes1):
        boxes1 = np.empty((0, 4))
    if not len(boxes2):
        boxes2 = np.empty((0, 4))

    if image is not None and image.acquisition_data is not None and image.acquisition_data.gsd is not None:
        gsd = np.asarray(image.acquisition_data.gsd)
    elif default_gsd is not None:
        gsd = np.asarray(default_gsd)
    else:
        gsd = None

    truth_centers = boxes1[:, :2] + (boxes1[:, 2:4] / 2)
    pred_centers = boxes2[:, :2] + (boxes2[:, 2:4] / 2)

    # Adjust the centers by the GSD
    if gsd is not None:
        truth_centers *= gsd
        pred_centers *= gsd

    return cdist(truth_centers, pred_centers, metric="euclidean")


def _agglomerative_clustering(
    boxes1,
    boxes2,
    image=None,
    default_gsd=None,
    *,
    distance_threshold: float,
):
    """Associates truth to predictions using agglomerative clustering.

    Args:
        boxes1: (N, 4) array of truth boxes in XYWH format.
        boxes2: (M, 4) array of prediction boxes in XYWH format.
        image: `colt.data.coco.CocoImage` of the containing image. Currently used just to read GSD information from
            `image.acquistion_data.gsd`
        default_gsd: GSD to use if the image does not provide it.
        distance_threshold: The distance to use for clustering.

    Returns:
        (N, M) array of distances between the center pixels of the truth and predictions, in GSD units.
        If `image.acquisition_data.gsd` is None, then no GSD adjustment is applied and the units are in
        pixels.
    """
    if not len(boxes1):
        return np.array([[]])
    if not len(boxes2):
        return np.array([[]])

    truth_centers = boxes1[:, [0, 1]] + (boxes1[:, [2, 3]] / 2)
    pred_centers = boxes2[:, [0, 1]] + (boxes2[:, [2, 3]] / 2)

    if image is not None and image.acquisition_data is not None and image.acquisition_data.gsd is not None:
        gsd = np.asarray(image.acquisition_data.gsd)
    elif default_gsd is not None:
        gsd = np.asarray(default_gsd)
    else:
        gsd = None

    # Adjust the centers by the GSD
    if gsd is not None:
        truth_centers *= gsd
        pred_centers *= gsd

    clusterer = AgglomerativeClustering(None, distance_threshold=distance_threshold)
    try:
        assignments = clusterer.fit_predict(truth_centers, pred_centers)
    except ValueError:
        assignments = np.zeros(truth_centers.shape[0])

    # Mock up distances
    # For each assignment, we select the first annotation to be the "centroid"
    # and set the distance to other members to be 1, else inf
    indices = (assignments[:, None] == assignments).argmax(axis=0)
    distances = np.ones((len(assignments), len(assignments))) * np.inf
    cols = np.arange(distances.shape[1])
    distances[indices, cols] = 1
    distances[np.diag_indices_from(distances)] = 0

    return distances


def agglomerative_clustering(
    distance_threshold: float,
) -> tp.Callable[..., np.ndarray]:
    """Gets a function to associate truth to predictions using agglomerative clustering.

    Args:
        distance_threshold: The distance to use for clustering.

    Returns:
        Function `_agglomerative_clustering` to perform the clustering.
    """
    return partial(_agglomerative_clustering, distance_threshold=distance_threshold)
