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
"""Class for a simple occupancy-based category filter.

This is a filter for handling misclassification errors in a dataset. It suggests dropping predictions
on an image-by-image basis. All predictions for categories for which there are no ground truth labels are dropped
with some probability.
"""

import numpy as np
import typing_extensions as tp

from .base import Filter
from .filter_output import FilterOutput


class CategoryFilter(Filter):
    """Filters out predictions in an image that contains no instances of ground truth with their category."""

    def __init__(self, prob: float = 0.9):
        """Create a CategoryFilter.

        Args:
            prob: Drop probability to assign to selected predictions.
        """
        self.prob = prob
        super().__init__()

    @tp.override
    def __call__(self, ds):
        noisy_anns = []
        for img in ds.truth.images:
            truth_anns = ds.truth.get_annotations_by_image(img)
            pred_anns = np.array(ds.preds.get_annotations_by_image(img))
            truth_cats_in_image = np.unique([ann.category_id for ann in truth_anns])
            pred_cats = np.array([ann.category_id for ann in pred_anns])

            preds_wo_truth_cat = pred_anns[np.isin(pred_cats, truth_cats_in_image, invert=True)]
            noisy_anns.extend([ann.id for ann in preds_wo_truth_cat])

        noisy_anns = np.array(noisy_anns)
        truth_probs, pred_probs = ds.get_drop_prob_array()

        NOISY_MASK = np.isin(ds.pred_ids, noisy_anns)
        pred_probs[NOISY_MASK] = self.prob

        # Mark all the GT as ignored. Do not alter the prediction mask as all predictions
        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
        truth_ignore_mask[:] = True

        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={"source_name": "CategoryFilter", "source_kwargs": {"prob": self.prob}},
        )

    @tp.override
    def plot_sample(self, ds, filter_output, img, thresh):
        img_obj = ds.truth.get_image(img)
        fig, ax = ds.truth.viz.image(img, show_annotations=False)

        anns = ds.preds.get_annotations_by_image(img)
        ann_ids = np.array([ann.id for ann in anns])
        kept = filter_output.threshold("preds", "below", thresh, True)
        filtered = filter_output.threshold("preds", "above", thresh, True)

        kept = ann_ids[np.isin(ann_ids, kept)]
        filtered = ann_ids[np.isin(ann_ids, filtered)]

        kept_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in kept]
        )
        kept_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in kept]
        )
        in_bounds = (kept_xs >= 0) & (kept_xs <= img_obj.width) & (kept_ys >= 0) & (kept_ys <= img_obj.height)
        kept_xs = kept_xs[in_bounds]
        kept_ys = kept_ys[in_bounds]

        filtered_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in filtered]
        )
        filtered_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in filtered]
        )
        in_bounds = (
            (filtered_xs >= 0) & (filtered_xs <= img_obj.width) & (filtered_ys >= 0) & (filtered_ys <= img_obj.height)
        )
        filtered_xs = filtered_xs[in_bounds]
        filtered_ys = filtered_ys[in_bounds]

        ax.scatter(x=kept_xs, y=kept_ys, color="blue", label="Kept", marker=".", s=50)
        ax.scatter(x=filtered_xs, y=filtered_ys, color="red", label="Filtered", marker="x", s=15)
        ax.legend()

        return fig, ax
