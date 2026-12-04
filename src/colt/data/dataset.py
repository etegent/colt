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
"""Classes and methods for managing object detection truth and predictions.

Exposes the `Dataset` class and methods for clustering and association of labels.
"""

from __future__ import annotations

import copy
import os
from collections import Counter
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
import typing_extensions as tp

from colt.association import AssociationCriteria, associate_euclidian_meters
from colt.types import BoolArray1D, FloatArray1D

from .coco import Coco, CocoAnnotation, CocoImage, ImageSpec
from .utils import PathLike, is_sequence_truthy

__all__ = ("Dataset",)


_NO_THRESHOLD = tp.Sentinel("_NO_THRESHOLD")


def _infer_association_criteria(criteria: AssociationCriteria) -> tp.Literal["max", "min"]:
    bbox1 = np.array([[0, 0, 1, 1]])
    bbox2 = np.array([[10, 10, 1, 1]])
    score_perfect = criteria(bbox1, bbox1)  # Self similarity.
    score_bad = criteria(bbox1, bbox2)

    return "max" if (score_perfect > score_bad).all() else "min"


class Dataset:
    """The underlying data structure for storing object detection datasets."""

    NO_PRED_SENTINEL: tp.ClassVar[int] = -1

    def __init__(
        self,
        truth: PathLike | Coco,
        preds: PathLike | Coco,
        association_threshold: float,
        association_criteria: AssociationCriteria = associate_euclidian_meters,
        default_gsd: tp.Sequence[float] | None = None,
        association_direction: tp.Literal["min", "max", "auto"] = "auto",
    ) -> None:
        """Instantiate a dataset.

        Args:
            truth: Path to or instantiated Coco object with ground truth annotations.
            preds: Path to or instantiated Coco object with predicted annotations.
            association_threshold: Threshold for filtering associations. Used to decide when a truth/prediction box
                pair is spatially matched.
            association_criteria: A function that computes association scores between two sets of XYWH bounding boxes.
            default_gsd: Ground Sample Distance (GSD) to use if the image does not provide it. Should be a tuple
                for (GSD width, GSD height). `None` is equivalent to a GSD of (1.0, 1.0).
            association_direction: Whether smaller ("min") or larger ("max") scores between a pair of boxes
                corresponds to better alignment. E.g., euclidean distance would be "min", IoU would be "max".
                Set to "auto" to infer automatically.
        """
        if association_direction not in ("min", "max", "auto"):
            msg = f"association_direction must be one of ('min', 'max', 'auto'). Got {association_direction}."
            raise ValueError(msg)

        if isinstance(truth, (str, os.PathLike, Path)):
            self.truth = Coco.from_json_file(truth)
        elif isinstance(truth, Coco):
            self.truth = truth
        else:
            msg = f"`truth` must be a `Coco` object or a path to one. Got {type(preds)}"
            raise TypeError(msg)

        if isinstance(preds, (str, os.PathLike, Path)):
            self.preds = Coco.from_json_file(preds)
        elif isinstance(preds, Coco):
            self.preds = preds
        else:
            msg = f"`preds` must be a `Coco` object or a path to one. Got {type(preds)}"
            raise TypeError(msg)

        self.association_criteria = association_criteria

        if association_direction == "auto":
            self.association_direction = _infer_association_criteria(association_criteria)
        else:
            self.association_direction = association_direction

        self.association_threshold = association_threshold
        self.default_gsd = default_gsd
        self._associated = False
        self._associated2 = False
        self._reload()

    def _reload(self):
        """Set attributes relating to the underlying truth/prediction Cocos for this dataset."""
        self.n_truth = len(self.truth.annotations)
        self.n_preds = len(self.preds.annotations)
        self.truth_ids = np.sort([ann.id for ann in self.truth.annotations])
        self.pred_ids = np.sort([ann.id for ann in self.preds.annotations])

        # Reset associate()
        if self._associated:
            self._associated = False
            del self.im_to_assoc_idx_map
            del self.truth_idx_to_id_map
            del self.association_dists
            del self.association_ids

        # Reset associate2()
        if self._associated2:
            self._associated2 = False
            del self.associations
        return self

    def associate2(self, *, force: bool = False):
        """Form an assocation dataframe.

        Args:
            force: Flag to force-regenerate the association table.

        Returns:
            A dataframe where each row is one truth/pred association. It has the following columns:

                * image_id: The image.id for the association
                * truth_idx: The index of the truth label into `self.truth.annotations`
                * pred_idx: The index of the prediction label into `self.preds.annotations`
                * truth_id: The ID of the truth label
                * pred_id: The ID of the prediction label
                * truth_category_id: The category ID of the truth label
                * pred_category_id: The category ID of the prediction label
                * same_category: A flag if the truth/pred pair have the same category ID.
                * score: The score for the association, as returned by association_criteria.

        """
        if self._associated2 and not force:
            # continue if already associated
            return None

        frames: list[pd.DataFrame] = []

        pbar = tqdm.tqdm(self.truth.iter.images_and_annotations, total=len(self.truth.images))
        total_n_truth = total_n_pred = 0

        _pred_id_to_idx_map = {a.id: i for i, a in enumerate(self.preds.annotations)}
        _truth_id_to_idx_map = {a.id: i for i, a in enumerate(self.truth.annotations)}

        for im, truth_anns in pbar:
            pred_anns = self.preds.get_annotations_by_image(im.file_name)
            n_truth = len(truth_anns)
            total_n_truth += n_truth

            n_preds = len(pred_anns)
            total_n_pred += len(pred_anns)

            if n_truth == 0 or n_preds == 0:
                # No possible associations :/
                continue

            truth_bboxes = np.array([ann.bbox for ann in truth_anns])
            pred_bboxes = np.array([ann.bbox for ann in pred_anns])

            scores = np.asarray(
                self.association_criteria(truth_bboxes, pred_bboxes, im, self.default_gsd), dtype=np.float64
            )
            expected_shape = (n_truth, n_preds)
            if scores.shape != expected_shape:
                raise ValueError(
                    f"association_criteria returned {scores.shape}, expected {expected_shape} for image {im.id}"
                )

            truth_idxs = np.asarray([_truth_id_to_idx_map[ann.id] for ann in truth_anns], dtype=np.int64)
            truth_ids = np.asarray([ann.id for ann in truth_anns], dtype=np.int64)
            truth_cats = np.asarray([ann.category_id for ann in truth_anns], dtype=np.int64)

            pred_idxs = np.asarray([_pred_id_to_idx_map[ann.id] for ann in pred_anns], dtype=np.int64)
            pred_ids = np.asarray([ann.id for ann in pred_anns], dtype=np.int64)
            pred_cats = np.asarray([ann.category_id for ann in pred_anns], dtype=np.int64)

            local_truth_idx, local_pred_idx = np.indices((n_truth, n_preds))
            local_truth_idx = local_truth_idx.ravel()
            local_pred_idx = local_pred_idx.ravel()

            frame = pd.DataFrame(
                {
                    "image_id": np.full(n_truth * n_preds, im.id, dtype=np.int64),
                    "truth_idx": truth_idxs[local_truth_idx],
                    "pred_idx": pred_idxs[local_pred_idx],
                    "truth_id": truth_ids[local_truth_idx],
                    "pred_id": pred_ids[local_pred_idx],
                    "truth_category_id": (truth_cats[local_truth_idx]),
                    "pred_category_id": (pred_cats[local_pred_idx]),
                    "score": scores.ravel(),
                }
            )

            frame["same_category"] = frame["truth_category_id"] == frame["pred_category_id"]
            frames.append(frame)

        ASSOCIATION_DTYPES = {
            "image_id": "int64",
            "truth_idx": "int64",
            "pred_idx": "int64",
            "truth_id": "int64",
            "pred_id": "int64",
            "truth_category_id": "int64",
            "pred_category_id": "int64",
            "same_category": "bool",
            "score": "float64",
        }
        if frames:
            self.associations = pd.concat(frames, ignore_index=True).astype(ASSOCIATION_DTYPES)
        else:
            self.associations = pd.DataFrame(
                {name: pd.Series(dtype=dtype) for name, dtype in ASSOCIATION_DTYPES.items()}
            )

        self._associated2 = True

    def get_associations(
        self,
        *,
        threshold: float | None | _NO_THRESHOLD = _NO_THRESHOLD,
        category: tp.Literal["same", "different", "any"] = "any",
        image_id: int | None = None,
        truth_id: int | None = None,
        pred_id: int | None = None,
        best_assoc_per_pred: bool = False,
    ) -> pd.DataFrame:
        """Get filtered associations.

        Args:
            threshold: An association threshold for filtering. If not provided, then ``self.association_threshold``
                shall be used. If explicitly `None`, then no filtering is performed.
            category: Flag for how category alignment should be handled. Options are:

                * 'same': Associations will only include truth/pred pairs with the same category ID.
                * 'different': Associations will only include pairs with different category IDs.
                * 'any': no filtering will be performed based on category ID.
            image_id: [Optional] Image ID to restrict to.
            truth_id: [Optional] Truth label ID to restrict to.
            pred_id: [Optional] Prediction label ID to restrict to.
            best_assoc_per_pred: Flag to return only the best truth (if any) per prediction.
                Note that NOT ALL predictions may be returned if `threshold is not None`

        Returns:
            A dataframe with the same columns as `self.associations` with only the filtered associations.

        See Also:
            self.truth_ids, self.pred_ids: Arrays of all label IDs.
        """
        self.associate2()

        query_parts = []

        if category == "same":
            query_parts.append("same_category")
        elif category == "different":
            query_parts.append("~same_category")
        elif category != "any":
            raise ValueError("category must be 'same', 'different', or 'any'")

        if image_id is not None:
            query_parts.append("image_id == @image_id")

        if truth_id is not None:
            query_parts.append("truth_id == @truth_id")

        if pred_id is not None:
            query_parts.append("pred_id == @pred_id")

        if threshold is not None:
            if threshold is _NO_THRESHOLD:
                threshold = self.association_threshold

            if self.association_direction == "min":
                query_parts.append("score <= @threshold")
            else:
                # max
                query_parts.append("score >= @threshold")

        if query_parts:
            query_str = " & ".join(f"({x})" for x in query_parts)
            ret_frame = self.associations.query(query_str)
        else:
            ret_frame = self.associations

        if best_assoc_per_pred:
            # For each prediction, take the association with the best score.
            pred_groups = ret_frame.groupby("pred_id")["score"]
            kept_idx = pred_groups.idxmax() if self.association_direction == "max" else pred_groups.idxmin()
            return ret_frame.loc[kept_idx]

        return ret_frame

    def associate(self, *, force: bool = False) -> None:
        """Perform association of truth to predictions.

        Populates multiple attributes. These are the most relevant:

        * `association_dists (FloatArray2D)`, `association_ids (intArray2D)`: Shape `(n_truth, m_preds)`:
            Each row corresponds to one truth annotation, and contains information on all predictions in the same image
            **with the same category as that truth**. If there are no predictions of the same category in the image, but
            there are predictions of other categories, one is associated with the truth arbitrarily.

            The `ids` array stores prediction IDs (the CocoAnnotation.id) and the `dists` array stores
            association distances.

        Returns:
            None
        """
        if self._associated and not force:
            # continue if already associated
            return None

        max_associations = 0

        if self.association_direction == "min":
            # smaller numbers are better.
            max_distance = np.finfo(np.float64).max
            inf_distance = np.inf
            sort_reverse = False
            argbest = np.argmin
            best = np.min
        else:
            # larger numbers are better.
            max_distance = np.finfo(np.float64).min
            inf_distance = -np.inf
            sort_reverse = True
            argbest = np.argmax
            best = np.max

        self.im_to_assoc_idx_map: tp.Mapping[int, slice] = {}  # Map of image ids to slices of the associations
        self.truth_idx_to_id_map: list[int] = []
        truth_pred_dist: list[list[float]] = []  # e.g., [[dist_to_p1, dist_to_p3], [dist_to_p2], [], ...]
        truth_pred_id: list[list[int]] = []  # e.g., [[101, 104], [203], [], ...]
        pbar = tqdm.tqdm(self.truth.iter.images_and_annotations, total=len(self.truth.images))
        for im, truth_anns in pbar:
            n_truth = len(truth_anns)
            start = len(truth_pred_dist)  # The index of the first truth in this image

            pred_anns = self.preds.get_annotations_by_image(im.file_name)
            n_preds = len(pred_anns)

            self.truth_idx_to_id_map.extend([ann.id for ann in truth_anns])
            truth_bboxes = np.array([ann.bbox for ann in truth_anns])
            truth_cats = np.array([ann.category_id for ann in truth_anns])

            pred_idx = np.array([ann.id for ann in pred_anns])
            pred_bboxes = np.array([ann.bbox for ann in pred_anns])
            pred_cats = np.array([ann.category_id for ann in pred_anns])

            # Get a matrix where distances[i, j] is the distance from truth i to pred j
            distances = self.association_criteria(truth_bboxes, pred_bboxes, im, self.default_gsd)

            if not len(pred_bboxes):
                # TODO: Possibly surprising behavior.
                #  No empty rows are added to `truth_pred_id` or `truth_pred_dist` map
                self.im_to_assoc_idx_map[im.id] = slice(start, start)
                continue

            if not len(distances):
                # No truth case. Every prediction is an unmatched false alarm.
                # TODO: Possibly surprising behavior.
                #  We create a phantom "truth" element in the truth_pred_{dist,id} arrays, one per FA.
                #  However, these lists are _supposed_ to correspond to truth objects!
                truth_pred_dist.extend([max_distance] for _ in range(n_preds))
                truth_pred_id.extend([i] for i in pred_idx.tolist())
                self.im_to_assoc_idx_map[im.id] = slice(start, len(truth_pred_dist))
                continue

            # Only match a prediction to a truth with a different category if we have no other choice
            wrong_cat_mask = truth_cats[:, None] != pred_cats  # BoolArray[num_truth, num_preds]
            distances[wrong_cat_mask] = max_distance

            # For each prediction `j`, matches[j] is the index of closest truth, and
            #  matches_distances[j] is the distance to that closest truth.
            # N.B. Multiple predictions can be mapped to the same truth.
            matches = argbest(distances, axis=0)  # IntArray[num_preds]
            matched_distances = best(distances, axis=0)  # FloatArray[num_preds]

            # Removing predictions that were closest to a truth of a different class
            # TODO: Store these so that we can use them later, they are FAs
            # wrong_class_mask = matched_distances == -np.inf
            # matches = matches[~wrong_class_mask]
            # matched_distances = matched_distances[~wrong_class_mask]
            # pred_idx = pred_idx[~wrong_class_mask]

            # Store the maximum number of predictions associated with a single GT.
            try:
                most_common_truth = Counter(matches).most_common(1)
                max_preds = most_common_truth[0][1]
            except IndexError:
                max_preds = 0

            if max_preds > max_associations:
                max_associations = max_preds

            # Sort by distance with tiebreaking on the matched_truth_idx, then prediction_idx.
            sorted_dists = sorted(zip(matched_distances, matches, pred_idx, strict=False), reverse=sort_reverse)
            pred_dists = [[] for _ in range(n_truth)]
            pred_ids = [[] for _ in range(n_truth)]

            for distance, matched_truth_idx, prediction_id in sorted_dists:
                pred_dists[matched_truth_idx].append(distance)
                pred_ids[matched_truth_idx].append(prediction_id)

            truth_pred_dist.extend(pred_dists)
            truth_pred_id.extend(pred_ids)

            self.im_to_assoc_idx_map[im.id] = slice(start, len(truth_pred_dist))

        # Turning the lists into a giant matrix that has all the distances
        # The prediction ids are stored like a "sidecar", where slices from the distances can be applied to them
        self.association_dists = np.ones((len(truth_pred_dist), max_associations)) * inf_distance
        self.association_ids = np.ones((len(truth_pred_dist), max_associations), dtype=np.int64) * self.NO_PRED_SENTINEL
        for i in range(len(self.association_dists)):
            these_dists = truth_pred_dist[i]
            these_ids = truth_pred_id[i]
            self.association_dists[i, : len(these_dists)] = these_dists
            self.association_ids[i, : len(these_ids)] = these_ids

        self._associated = True

    def group(self, group_dist: float | None = None):
        """Use distances between truth or predictions to group them together. Useful for FP grouping etc."""
        # TODO: Handle images with no annotations
        # TODO: Make returned groups explicit or store separately from baseline associations.
        max_associations = 0
        sort_reverse = True
        if group_dist is None:
            group_dist = self.association_threshold

        self.im_to_assoc_idx_map: tp.Mapping[int, slice] = {}  # Map of image ids to slices of the associations
        self.truth_idx_to_id_map = []
        truth_pred_dist = []
        truth_pred_id = []
        pbar = tqdm.tqdm(self.truth.iter.images_and_annotations, total=len(self.truth.images))
        for im, anns_truth in pbar:
            n_truth = len(anns_truth)
            start = len(truth_pred_dist)  # The index of the first truth in this image

            anns_preds = self.preds.get_annotations_by_image(im.file_name)
            try:
                anns_preds = sorted(anns_preds, key=lambda ann: ann.metadata["score"], reverse=True)
                anns_truth = sorted(anns_truth, key=lambda ann: ann.metadata["score"], reverse=True)
            except (KeyError, TypeError):
                pass

            bboxes_truth = []
            cats_truth = []
            for ann in anns_truth:
                self.truth_idx_to_id_map.append(ann.id)
                bboxes_truth.append(ann.bbox)
                cats_truth.append(ann.category_id)

            anns_preds_idx = []
            bboxes_preds = []
            cats_preds = []
            for ann in anns_preds:
                anns_preds_idx.append(ann.id)
                bboxes_preds.append(ann.bbox)
                cats_preds.append(ann.category_id)

            bboxes_truth = np.array(bboxes_truth)
            bboxes_preds = np.array(bboxes_preds)
            anns_preds_idx = np.array(anns_preds_idx)
            cats_truth = np.array(cats_truth)
            cats_preds = np.array(cats_preds)

            # Get a matrix where distances[i, j] is the distance from truth i to pred j
            distances = self.association_criteria(bboxes_truth, bboxes_preds, im, self.default_gsd)
            distances[cats_truth[:, None] != cats_preds] = np.inf

            distances[np.tril_indices_from(distances, -1)] = np.inf
            distances[distances > group_dist] = np.inf

            mask = ~np.isinf(distances)
            if not len(mask):
                self.im_to_assoc_idx_map[im.id] = slice(start, start)
                continue
            matches = mask.argmax(axis=0)
            cols = np.arange(distances.shape[1])
            matched_distances = distances[matches, cols]

            sort_reverse = False

            # # Removing predictions that were closest to a truth of a different class
            # # TODO: Not sure if this is necessary for grouping
            # wrong_class_mask = matched_distances == -np.inf
            # matches = matches[~wrong_class_mask]
            # matched_distances = matched_distances[~wrong_class_mask]
            # anns_1_idx = anns_1_idx[~wrong_class_mask]

            try:
                max_preds = Counter(matches).most_common(1)[0][1]
            except IndexError:
                max_preds = 0

            if max_preds > max_associations:
                max_associations = max_preds

            # For every truth, add its matched predictions by distance in order
            # Also track their global ids
            sorted_dists = sorted(zip(matched_distances, matches, anns_preds_idx, strict=False), reverse=sort_reverse)
            pred_dists = [[] for _ in range(n_truth)]
            pred_ids = [[] for _ in range(n_truth)]

            for d in sorted_dists:
                pred_dists[d[1]].append(d[0])
                pred_ids[d[1]].append(d[2])

            truth_pred_dist.extend(pred_dists)
            truth_pred_id.extend(pred_ids)

            self.im_to_assoc_idx_map[im.id] = slice(start, len(truth_pred_dist))

        # Turning the lists into a giant matrix that has all the distances
        # The prediction ids are stored like a "sidecar", where slices from the distances can be applied to them
        self.association_dists = np.ones((len(truth_pred_dist), max_associations)) * np.inf
        self.association_ids = np.ones((len(truth_pred_dist), max_associations), dtype=np.int64) * -1
        for i in range(len(self.association_dists)):
            these_dists = truth_pred_dist[i]
            these_ids = truth_pred_id[i]
            self.association_dists[i, : len(these_dists)] = these_dists
            self.association_ids[i, : len(these_ids)] = these_ids

    def _truth_hash(self) -> int:
        """Hash this dataset based only on GT annotations."""
        return hash((*self.truth_ids,))

    def _preds_hash(self) -> int:
        """Hash this dataset based only on predictions."""
        return hash((*self.pred_ids,))

    def __hash__(self):
        """Hash this dataset. It is based on the ids of the GT and predictions."""
        return hash((*self.truth_ids, *self.pred_ids))

    def copy(self) -> Dataset:
        """Get a copy of this dataset."""
        return copy.deepcopy(self)

    @staticmethod
    def after_association_only(f):
        """Enforces that `f` can only be run after association has been completed."""

        @wraps(f)
        def wrapper(self: Dataset, *args, **kwargs):
            if not self._associated:
                msg = f"{f.__qualname__} cannot be run prior to association! Call `self.associate()` first."
                raise RuntimeError(msg)
            return f(self, *args, **kwargs)

        return wrapper

    @staticmethod
    def _1d_to_2d_mask_gen(
        A, op: tp.Literal["min", "max"] | float = "min", direction: tp.Literal["left", "right"] | None = "right"
    ):
        """Slice an array into a mask that can be used for indexing.

        Slices a (N, M) array `A` such that a new 1d array consisting of
            - The smallest element (`op` == "min")
            - A specific element (`op` == element)
            - The largest element (`op` == "max")

        and

            - Everything after it (`direction` == "right")
            - Only it (`direction` == `None`)
            - Everything before it (`direction` == "left")

        for each row in `A` is produced.
        """
        remove_last_dim = False

        if op == "min":
            idx = A.argmin(axis=1)
        elif op == "max":
            idx = A.argmax(axis=1)
        else:
            # TODO: Robustify this, right now it assumes one type of sorting
            if A.shape[1] == 1:
                # If there's only one column, we always grab that index
                A = np.hstack((A, np.empty_like(A)))
                A[:, 1] = np.inf
                remove_last_dim = True
            condition = op < A
            all_below_threshold = ~np.any(condition, axis=1)
            # np.argmax on a boolean array finds the index of the first True value.
            # If a row has no True values, np.argmax defaults to 0.
            idx = np.argmax(condition, axis=1)
            # If no entries are below the threshold, change the max index from the start to the end
            idx[all_below_threshold] = A.shape[1]

        idx = idx[:, None]
        rng = np.arange(A.shape[1])

        if direction == "right":
            mask = rng >= idx
        elif direction == "left":
            mask = rng < idx
        else:
            mask = rng == idx

        if not remove_last_dim:
            return mask

        return mask[:, :1]

    @after_association_only
    def get_best_pred_ids(self) -> np.ndarray:
        """Get the closest-matched prediction for every truth.

        Returns:
            (`self.num_truth`, ) array of prediction ids.
        """
        mask = self._1d_to_2d_mask_gen(self.association_dists, "min", None)
        return self.association_ids[mask]

    def get_preds(self, pred_ids: np.ndarray) -> list[CocoAnnotation]:
        """Get the annotations objects that correspond to a list of pred ids.

        Args:
            pred_ids: The ids of the annotations to fetch.

        Returns:
            |pred_ids| list of `CocoAnnotation` objects.
        """
        return [self.preds.get_annotation(pred_id) for pred_id in pred_ids]

    def get_truth(self, truth_ids: np.ndarray) -> list[CocoAnnotation]:
        """Get the annotations objects that correspond to a list of truth ids.

        Args:
            truth_ids: The ids of the annotations to fetch.

        Returns:
            |truth_ids| list of `CocoAnnotation` objects.
        """
        return [self.truth.get_annotation(truth_id) for truth_id in truth_ids]

    @after_association_only
    def get_image_associations(self, image: ImageSpec) -> slice:
        """Get a slice for the associations that correspond to a single image.

        Returns:
            Array of truth and predictions from a single image.
        """
        img_id = self.truth.get_image(image).id
        return self.im_to_assoc_idx_map[img_id]

    @after_association_only
    def slice_distance(self, thresh: float, mode: tp.Literal["min", "max"] = "min") -> np.ndarray:
        """Get an array of the ids of predictions that are at least `thresh` away from the closest truth.

        Args:
            thresh: The distance to a ground truth beyond which a prediction is included.
            mode: Whether greater (max) or lesser (min) distance is considered closer.

        Returns:
            Array of prediction ids.
        """
        ids = self.association_ids[
            self._1d_to_2d_mask_gen(self.association_dists, thresh, direction="right" if mode == "min" else "left")
        ]
        return self.remove_placeholders(ids)

    @after_association_only
    def get_TPs(self) -> np.ndarray:
        """Get an array of the ids of True Positive predictions."""
        # "max" = get pred ids that are at Most `thresh` away from their associated truth.
        # NOTE: There is potential overlap between TPs and FAs, since both include
        #   pred ids that are exactly `thresh` away from their associated truth.
        return self.slice_distance(self.association_threshold, mode="max")

    @after_association_only
    def build_TP_GC(self) -> Coco:
        """Builds a Coco consisting of only TPs from this dataset.

        Retuns:
            A new `Coco` made up of only Tps from this dataset.
        """
        tp_pred_ids = self.get_TPs().tolist()
        # Please do not mutate preds in the sliced dataset
        self.tp_gc = self.slice(pred_ids=tp_pred_ids, in_place=False).preds
        return self.tp_gc

    @after_association_only
    def get_FAs(self) -> np.ndarray:
        """Get an array of the ids of FA predictions.

        Returns:
            Array of prediction ids.
        """
        return self.slice_distance(self.association_threshold)

    @after_association_only
    def build_FA_GC(self) -> Coco:
        """Builds a Coco consisting of only FAs from this dataset.

        Note:
            This can be (and is) used as 'truth' to perfrom association among FAs for grouping.

        Retuns:
            A new `Coco` made up of only FAs from this dataset.
        """
        fa_pred_ids = self.get_FAs().tolist()
        # Please do not mutate preds in the sliced dataset
        self.fa_gc = self.slice(pred_ids=fa_pred_ids, in_place=False).preds
        return self.fa_gc

    @after_association_only
    def get_field(self, field_name: str, key: str | None = None) -> np.ndarray:
        """Populate an array parallel with `self.association_ids` that contains the data from the given field.

        Args:
            field_name: The name of the field to get. Must be a valid `CocoAnnotation` field.
            key: Optional key into the above field if it is a mapping (metadata, e.g.).

        Returns:
            An array with the same shape as `self.association_ids` populated with the field's data.
        """
        # TODO: This could set the given field/key on the Dataset object for reuse across filters
        result = np.zeros_like(self.association_ids, dtype=object)

        for i, ids in enumerate(self.association_ids):
            if key is None:
                field_vals = [getattr(self.preds.get_annotation(i), field_name) if i != -1 else -1 for i in ids]
            else:
                field_vals = [getattr(self.preds.get_annotation(i), field_name)[key] if i != -1 else -1 for i in ids]
            result[i] = field_vals

        return result

    @after_association_only
    def get_truth_id_from_idx(self, idx: int) -> CocoAnnotation:
        """Get truth annotation from its index in the association arrays.

        Args:
            idx: The index of the truth annotation.

        Returns:
            The annotation's object.
        """
        return self.truth.get_annotation(self.truth_idx_to_id_map[idx])

    @after_association_only
    def get_image_from_truth_idx(self, idx: int) -> CocoImage:
        """Get an image object from the index of one of its truth annoations in the association array.

        Args:
            idx: The index of the truth annotation.

        Returns:
            The image object corresponding to the annotation at the given idx.
        """
        return self.truth.get_image(self.get_truth_id_from_idx(idx).image_id)

    def slice(
        self,
        *,
        truth_ids: list[int] | None = None,
        pred_ids: list[int] | None = None,
        in_place: bool = False,
    ) -> Dataset:
        """Slice this dataset based on prediction or truth annotation ids.

        Notes:
            If the given list of ids is empty, this returns an empty list.

        Args:
            truth_ids: The ids of the ground truth annotations of the returned `Dataset`.
                Default is None, to not perform slicing.
            pred_ids: The ids of the predicted annotations of the returned `Dataset`.
                Default is None, to not perform slicing.
            in_place: Whether to mutate this dataset in place or perform the slice on a copy.

        Returns:
            The new dataset.
        """
        new_ds = self if in_place else self.copy()

        if truth_ids is not None:
            new_ds.truth = new_ds.truth.slice(annotations=truth_ids, copy_entities=False)

        if pred_ids is not None:
            new_ds.preds = new_ds.preds.slice(annotations=pred_ids, copy_entities=False)

        return new_ds._reload()

    def remove_slice(
        self,
        *,
        truth_ids: tp.Collection[int] | None = None,
        pred_ids: tp.Collection[int] | None = None,
        in_place: bool = False,
    ) -> Dataset:
        """Remove a slice of this dataset based on prediction or truth annotation ids.

        Args:
            truth_ids: The ids of the ground truth annotations not in the returned `Dataset`.
            pred_ids: The ids of the predicted annotations not in the returned `Dataset`.
            in_place: Whether to mutate this dataset in place or perform the slice on a copy.

        Returns:
            The new dataset.
        """
        new_ds = self if in_place else self.copy()

        if is_sequence_truthy(truth_ids):
            new_ds.truth.remove_slice(annotations=truth_ids, in_place=True)

        if is_sequence_truthy(pred_ids):
            new_ds.preds.remove_slice(annotations=pred_ids, in_place=True)

        return new_ds._reload()

    def add_slice(
        self,
        *,
        truth_anns: tp.Collection[CocoAnnotation] | None = None,
        pred_anns: tp.Collection[CocoAnnotation] | None = None,
        in_place: bool = False,
    ) -> Dataset:
        """Slice this dataset based on prediction or truth annotation ids.

        Args:
            truth_anns: The ground truth annotation objects to add.
            pred_anns: The predicted annotation objects to add.
            in_place: Whether to mutate this dataset in place or add the annotations to a copy.

        Returns:
            The new dataset.
        """
        new_ds = self if in_place else self.copy()

        if is_sequence_truthy(truth_anns):
            new_ds.truth.add_annotations(annotations=truth_anns)

        if is_sequence_truthy(pred_anns):
            new_ds.preds.add_annotations(annotations=pred_anns)

        return new_ds._reload()

    @staticmethod
    def remove_placeholders(association_ids: np.ndarray[tp.Any, np.dtype[np.int_]]) -> np.ndarray:
        """Gets association ids that aren't placeholder values (-1).

        Args:
            association_ids: The array of ids to remove from.

        Returns:
            Flat array of ids.
        """
        return association_ids[association_ids != Dataset.NO_PRED_SENTINEL]

    def get_drop_prob_array(self) -> tuple[FloatArray1D, FloatArray1D]:
        """Construct the truth and prediction drop probability arrays suitable for this dataset.

        Returns:
            Pair of numpy arrays to store drop probabilities: (truth drop probabilities, prediction drop probabilities)
        """
        return np.zeros(self.n_truth, dtype=np.float32), np.zeros(self.n_preds, dtype=np.float32)

    def get_ignore_mask_arrays(self) -> tuple[BoolArray1D, BoolArray1D]:
        """Construct the truth and prediction ignore_mask arrays suitable for this dataset.

        Returns:
            Pair of numpy arrays to store ignore masks for this dataset: (truth ignore mask, prediction ignore mask).
        """
        return np.zeros(self.n_truth, dtype=np.bool), np.zeros(self.n_preds, dtype=np.bool)
