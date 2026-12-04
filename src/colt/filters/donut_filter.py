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
"""Class for mitigating sparsity using a simple nearest-neighbor distance heuristic."""

import numpy as np
import typing_extensions as tp
from matplotlib.patches import Circle

from .base import Filter
from .filter_output import FilterOutput


class DonutFilter(Filter):
    """Filters out predictions that are too far from any given ground truth annotation."""

    def __init__(self, donut_threshold: float, prob: float = 0.9) -> None:
        """Initialize the donut filter.

        Args:
            donut_threshold: The distance from any truth annotation above which FAs will be excluded.
            prob: The probability to apply to noisy annotations.
        """
        self.prob = prob
        self.donut_threshold = donut_threshold
        super().__init__()

    @tp.override
    def __call__(self, ds):
        ds.associate()

        # Note that these are necessarily FAs since they are too far from a GT.
        too_far_fas = ds.slice_distance(self.donut_threshold)
        ISOLATED_FA_MASK = np.isin(ds.pred_ids, too_far_fas)  # result is True where a pred id is a "too far FA"

        truth_probs, pred_probs = ds.get_drop_prob_array()
        pred_probs[ISOLATED_FA_MASK] = self.prob

        # ignore truth annotations
        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
        truth_ignore_mask[:] = True
        # pred_ignore_mask[~ISOLATED_FA_MASK] = True  # We could also ignore just TPs?

        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={
                "source_name": "DonutFilter",
                "source_kwargs": {"donut_threshold": self.donut_threshold, "prob": self.prob},
            },
        )

    @tp.override
    def plot_sample(self, ds, filter_output, img, thresh):
        img_obj = ds.truth.get_image(img)
        gsd = np.mean(img_obj.acquisition_data.gsd)
        fig, ax = ds.truth.viz.image(img, show_annotations=False)
        for truth_ann in ds.truth.get_annotations_by_image(img):
            x, y, w, h = truth_ann.bbox
            x, y = x + (w / 2), y + (h / 2)
            inner_rad = Circle(
                (x, y), ds.association_threshold / gsd, fill=False, edgecolor="blue", linestyle="solid", linewidth=2
            )
            outer_rad = Circle(
                (x, y), self.donut_threshold / gsd, fill=False, edgecolor="blue", linestyle="dashed", linewidth=0.5
            )
            ax.add_patch(inner_rad)
            ax.add_patch(outer_rad)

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
        filtered_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in filtered]
        )
        filtered_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in filtered]
        )

        kept_in_bounds = (kept_xs >= 0) & (kept_xs <= img_obj.width) & (kept_ys >= 0) & (kept_ys <= img_obj.height)
        filtered_in_bounds = (
            (filtered_xs >= 0) & (filtered_xs <= img_obj.width) & (filtered_ys >= 0) & (filtered_ys <= img_obj.height)
        )
        # TODO: This should be configurable
        # good_enough_score = scores > 0.1
        # in_bounds = in_bounds & good_enough_score

        ax.scatter(
            x=filtered_xs[filtered_in_bounds],
            y=filtered_ys[filtered_in_bounds],
            color="red",
            label="Filtered",
            marker="x",
            s=50,
        )
        ax.scatter(
            x=kept_xs[kept_in_bounds],
            y=kept_ys[kept_in_bounds],
            color="red",
            label="Kept",
            marker=".",
            s=50,
        )
        ax.legend()

        return fig, ax
