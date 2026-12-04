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
"""Filter for flagging images with poor ground truth labels via confident learning.

This module integrates Cleanlab's Confident Learning (CL) framework into the
filtering pipeline to systematically identify label noise and annotation errors.

Confident Learning works by cross-referencing given labels with out-of-sample
predicted probabilities from a trained model. It computes class-specific thresholds
to estimate the joint distribution of given labels and true latent labels. This
allows the system to separate random data uncertainty from systematic annotation
errors without assuming perfect model accuracy.
"""

import importlib.util
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
import typing_extensions as tp

from .base import Filter
from .filter_output import FilterOutput

__all__ = ("CleanlabClassificationFilter", "CleanlabDetectionFilter")


class _BaseCleanlabFilter(Filter, ABC):
    """Abstract base class establishing shared data preparation frameworks for Cleanlab filters."""

    def __init__(self) -> None:
        """Initialize the shared Cleanlab core state."""
        # Fail instantiation if cleanlab is missing
        if importlib.util.find_spec("cleanlab") is None:
            msg = "cleanlab could not be imported. Install it with `pip install colt[cleanlab]`"
            raise ImportError(msg)
        super().__init__()

    @abstractmethod
    def _prepare_data(self, ds, cat_ids: dict, num_classes: int) -> tuple[tp.Any, tp.Any, tp.Any]:
        """Transforms structural dataset arrays into Cleanlab-ready structures.

        Args:
            ds: The source dataset object container holding association matrices.
            cat_ids: Dictionary mapping category IDs to sequential class index integers.
            num_classes: Total count of categories in the dataset schema.

        Returns:
            tuple: (labels, predictions, lookup_data)
        """
        pass

    @abstractmethod
    def _compute_and_map_scores(self, labels, predictions, lookup_data, ds, truth_probs, pred_probs) -> None:
        """Invokes specialized cleanlab ranking metrics and maps results back to drop probabilities."""
        pass

    @tp.override
    def __call__(self, ds):
        ds.associate()

        truth_probs, pred_probs = ds.get_drop_prob_array()
        truth = ds.truth

        # Extract unified category indexing variables
        cat_ids = {cat.id: i for i, cat in enumerate(truth.categories)}
        num_classes = len(cat_ids)

        # Format dataset components based on concrete implementations
        labels, predictions, lookup_data = self._prepare_data(ds, cat_ids, num_classes)

        # Handle early exit safely if zero valid evaluation instances exist
        if len(labels) == 0:
            truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
            return FilterOutput(
                ds.truth_ids,
                ds.pred_ids,
                truth_probs,
                pred_probs,
                truth_ignore_mask,
                pred_ignore_mask,
                metadata={"source_name": self.__class__.__name__, "source_kwargs": {}},
            )

        # Execute specialized scoring algorithms and map inverted metrics in-place
        self._compute_and_map_scores(labels, predictions, lookup_data, ds, truth_probs, pred_probs)

        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()

        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={
                "source_name": self.__class__.__name__,
                "source_kwargs": {},
            },
        )


class CleanlabClassificationFilter(_BaseCleanlabFilter):
    """Filters out individual ground truth target annotations based on image-level classification label noise.

    This filter processes datasets containing a simplified topology of exactly one target and one
    prediction per image. It formats the data into flat categorical arrays and corresponding
    probability distribution vectors to invoke Cleanlab's multiclass classification algorithms.
    The resulting continuous quality metrics are linearly inverted and mapped directly back to
    global annotation drop probability tracks.
    """

    @tp.override
    def _prepare_data(self, ds, cat_ids: dict, num_classes: int) -> tuple:
        # TODO: This is busted, as it doesn't grab the most localized prediction for each GT.
        truth = ds.truth
        preds = ds.preds

        all_image_ids = [image.id for image in truth.images]
        gt_by_image = defaultdict(list)
        for ann in truth.annotations:
            gt_by_image[ann.image_id].append(ann)

        preds_by_image = defaultdict(list)
        for ann in preds.annotations:
            preds_by_image[ann.image_id].append(ann)

        cleanlab_labels = []
        cleanlab_predictions = []

        for img_id in all_image_ids:
            img_anns = gt_by_image[img_id]
            img_preds = preds_by_image[img_id]

            # Map the singular ground truth annotation's category index
            true_class_idx = cat_ids[img_anns[0].category_id] if len(img_anns) > 0 else 0
            cleanlab_labels.append(true_class_idx)

            # Build a 1D multiclass classification probability row vector
            if len(img_preds) > 0:
                pred_ann = img_preds[0]
                pred_class_idx = cat_ids[pred_ann.category_id]
                confidence = float(pred_ann.metadata.get("score", 1) if pred_ann.metadata else 1)

                # Distribute remaining confidence equally among non-predicted classes
                other_classes_count = num_classes - 1
                leftover_prob = (1.0 - confidence) / other_classes_count if other_classes_count > 0 else 0.0

                prob_row = np.full(num_classes, leftover_prob, dtype=float)
                prob_row[pred_class_idx] = confidence
            else:
                # Uniform distribution if no predictions exist
                prob_row = np.full(num_classes, 1.0 / num_classes, dtype=float)

            cleanlab_predictions.append(prob_row)

        return np.array(cleanlab_labels, dtype=int), np.array(cleanlab_predictions, dtype=float), all_image_ids

    @tp.override
    def _compute_and_map_scores(self, labels, predictions, lookup_data, ds, truth_probs, pred_probs) -> None:
        import cleanlab.rank as cl_rank

        # Calculate continuous class quality scores (0 to 1) per independent image frame
        quality = cl_rank.get_label_quality_scores(labels=labels, pred_probs=predictions)
        image_drop_probs = {img_id: (1.0 - float(quality[idx])) for idx, img_id in enumerate(lookup_data)}

        # Propagate drop probabilities back to all ground truth and predictions
        for idx, ann in enumerate(ds.truth.annotations):
            if ann.image_id in image_drop_probs:
                truth_probs[idx] = image_drop_probs[ann.image_id]
                pred_probs[idx] = image_drop_probs[ann.image_id]


class CleanlabDetectionFilter(_BaseCleanlabFilter):
    """Filters object detection datasets based on localized, cluster-level label quality scores.

    This filter breaks images down into independent virtual scenes for each
    ground truth target. For every target, it gathers the complete group of associated True
    Positive predictions from the dataset's association matrix. Cleanlab evaluates this
    entire prediction cluster against the target boundaries to compute a label quality score.
    These metrics are linearly inverted into continuous drop probabilities, leaving unassociated targets untouched.
    """

    @tp.override
    def _prepare_data(self, ds, cat_ids: dict, num_classes: int) -> tuple:
        truth = ds.truth
        tp_preds = ds.build_TP_GC()
        sorted_cat_items = sorted(cat_ids.items(), key=lambda item: item)

        cleanlab_labels = []
        cleanlab_predictions = []
        detection_lookup = {}

        # Map global unique IDs to sequential array indices within the True Positive subset
        tp_id_to_idx = {ann.id: i for i, ann in enumerate(tp_preds.annotations)}

        assoc_ids = ds.association_ids
        assoc_dists = ds.association_dists
        num_cols = assoc_ids.shape[1]

        # Process each ground truth annotation tracked by the dataset association matrices
        for row_idx in range(len(assoc_ids)):
            gt_ann = ds.get_truth_id_from_idx(row_idx)

            # Locate the original, global tracking index for this ground truth annotation
            gt_idx = next((i for i, ann in enumerate(truth.annotations) if ann.id == gt_ann.id), None)
            if gt_idx is None:
                continue

            # Extract associated predictions that survived the True Positive threshold filter
            associated_tp_anns = []
            for col in range(num_cols):
                pred_id = int(assoc_ids[row_idx, col])
                dist_val = assoc_dists[row_idx, col]

                # Terminal column padding markers signify the end of matches for this row
                if pred_id == -1 or dist_val == np.inf:
                    continue

                # Exclude predictions filtered out as False Alarms
                if pred_id in tp_id_to_idx:
                    tp_idx = tp_id_to_idx[pred_id]
                    associated_tp_anns.append(tp_preds.annotations[tp_idx])

            # Ignore ground truth annotations that possess zero associated True Positives
            if not associated_tp_anns:
                continue

            # Map the primary match to its location within the sequential tracking arrays
            primary_pred_id = associated_tp_anns[0].id
            primary_pred_idx = tp_id_to_idx[primary_pred_id]

            # Generate a unique string token identifying this isolated bounding box pair instance
            fake_img_id = f"fake_img_gt_{gt_idx}_pred_{primary_pred_idx}"

            # Format the localized Ground Truth matrix profile
            class_labels = np.array([cat_ids[gt_ann.category_id]], dtype=int)
            gt_bboxes_xyxy = np.array([gt_ann.bbox], dtype=float)
            gt_bboxes_xyxy[:, 2] += gt_bboxes_xyxy[:, 0]  # x2 = x1 + w
            gt_bboxes_xyxy[:, 3] += gt_bboxes_xyxy[:, 1]  # y2 = y1 + h

            cleanlab_labels.append(
                {
                    "bboxes": gt_bboxes_xyxy,
                    "labels": class_labels,
                    "image_name": fake_img_id,
                }
            )

            # Sort and build the class-specific array matrices expected by Cleanlab
            image_preds_per_class = []
            for class_id, _ in sorted_cat_items:
                class_anns = [p for p in associated_tp_anns if p.category_id == class_id]
                num_preds = len(class_anns)

                if num_preds > 0:
                    class_matrix = np.empty((num_preds, 5), dtype=float)
                    class_matrix[:, :4] = [p.bbox for p in class_anns]
                    class_matrix[:, 2] += class_matrix[:, 0]  # x2 = x1 + w
                    class_matrix[:, 3] += class_matrix[:, 1]  # y2 = y1 + h
                    class_matrix[:, 4] = [
                        float(p.metadata.get("score", 1.0) if p.metadata else 1.0) for p in class_anns
                    ]
                else:
                    class_matrix = np.empty((0, 5), dtype=float)

                image_preds_per_class.append(class_matrix)

            cleanlab_predictions.append(image_preds_per_class)

            # Store mapping references to correctly update truth_probs and pred_probs arrays later
            current_sample_idx = len(cleanlab_labels) - 1
            detection_lookup[current_sample_idx] = (gt_idx, primary_pred_idx)

        return cleanlab_labels, cleanlab_predictions, detection_lookup

    @tp.override
    def _compute_and_map_scores(self, labels, predictions, lookup_data, ds, truth_probs, pred_probs) -> None:
        import cleanlab.object_detection.rank as od_rank

        # Calculate continuous object detection quality metrics (0 to 1) per synthetic instance pair
        quality = od_rank.get_label_quality_scores(labels=labels, predictions=predictions)

        # Map linear inverse quality to direct annotation index probabilities
        # lookup_data is a dict mapping: sample_idx -> (truth_ann_idx, pred_ann_idx)
        for idx, score in enumerate(quality):
            t_idx, p_idx = lookup_data[idx]
            drop_prob = 1.0 - float(score)

            if t_idx is not None:
                truth_probs[t_idx] = drop_prob
            if p_idx is not None:
                pred_probs[p_idx] = drop_prob
