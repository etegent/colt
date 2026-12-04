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
"""Filter for removing certain false positive predictions which are tightly grouped."""

import numpy as np
import typing_extensions as tp
from matplotlib.patches import Circle

from colt.data import Dataset

from .base import Filter
from .filter_output import FilterOutput


class GroupedFAFilter(Filter):
    """Filters out false alarms that are grouped together. Filters all but the highest-confidence FA from any group."""

    def __init__(self, group_thresh: float | None = None, prob: float = 0.9):
        """Initialize a FA grouping filter.

        Args:
            group_thresh: The threshold required for two annotations to be grouped.
                Defaults to `association_threshold` of the Dataset.
            prob: The drop probability to apply to noisy annotations.
        """
        self.group_thresh = group_thresh
        self.prob = prob

    @tp.override
    def __call__(self, ds):
        ds.associate()

        # Dataset that has predictions being associated to themselves
        fa_gc = ds.build_FA_GC()
        fa_grouped_ds = Dataset(fa_gc, fa_gc, ds.association_threshold)

        if self.group_thresh is None:
            self.group_thresh = ds.association_threshold

        fa_grouped_ds.group(group_dist=self.group_thresh)

        # The first element of each row (group) of association ids is the annotation to be kept from the group
        grouped_fa_ids = fa_grouped_ds.association_ids[:, 1:]
        grouped_fa_ids = ds.remove_placeholders(grouped_fa_ids)
        GROUPED_FA_MASK = np.isin(ds.pred_ids, grouped_fa_ids)

        truth_probs, pred_probs = ds.get_drop_prob_array()
        pred_probs[GROUPED_FA_MASK] = self.prob

        # Need to note that we only operated on the set of FAs
        truth_mask, _ = ds.get_ignore_mask_arrays()
        truth_mask[:] = True

        # We count _all_ FAs as acted upon, not merely the ones which are GROUPED.
        pred_mask = np.isin(ds.pred_ids, ds.get_FAs(), invert=True)

        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_mask,
            pred_mask,
            metadata={
                "source_name": "GroupedFAFilter",
                "source_kwargs": {"group_thresh": self.group_thresh, "prob": self.prob},
            },
        )

    @tp.override
    def plot_sample(self, ds, filter_output, img, thresh):
        img_obj = ds.truth.get_image(img)
        gsd = np.mean(img_obj.acquisition_data.gsd)
        fig, ax = ds.truth.viz.image(img, show_annotations=False)

        anns = ds.preds.get_annotations_by_image(img)
        ann_ids = np.array([ann.id for ann in anns])
        kept = filter_output.threshold("preds", "below", thresh, True)
        filtered = filter_output.threshold("preds", "above", thresh, True)

        kept = ann_ids[np.isin(ann_ids, kept)]
        filtered = ann_ids[np.isin(ann_ids, filtered)]

        center_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in kept]
        )
        center_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in kept]
        )
        in_bounds = (center_xs >= 0) & (center_xs <= img_obj.width) & (center_ys >= 0) & (center_ys <= img_obj.height)
        center_xs = center_xs[in_bounds]
        center_ys = center_ys[in_bounds]

        member_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in filtered]
        )
        member_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in filtered]
        )
        in_bounds = (member_xs >= 0) & (member_xs <= img_obj.width) & (member_ys >= 0) & (member_ys <= img_obj.height)
        member_xs = member_xs[in_bounds]
        member_ys = member_ys[in_bounds]

        for x, y in zip(center_xs, center_ys, strict=False):
            inner_rad = Circle(
                (x, y), self.group_thresh / gsd, fill=False, edgecolor="blue", linestyle="solid", linewidth=2
            )
            ax.add_patch(inner_rad)

        ax.scatter(x=center_xs, y=center_ys, color="blue", label="Kept", marker=".", s=50)
        ax.scatter(x=member_xs, y=member_ys, color="red", label="Filtered", marker="x", s=15)
        ax.legend()

        return fig, ax
