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

from typing import TYPE_CHECKING

import numpy as np
import typing_extensions as tp

from colt.filters import Filter, FilterOutput

if TYPE_CHECKING:
    from colt.data import Dataset

    from .combiner_functions import CombinerFunction


def _normalize_filter_input(filt: Filter | tuple[Filter, dict]) -> tuple[Filter, dict]:
    if isinstance(filt, Filter):
        return filt, {}
    return filt


class FilterCombiner:
    """Runs the filters and aggregates their results from filtering a dataset."""

    def __init__(
        self,
        filters: tp.Iterable[Filter | tuple[Filter, dict]],
        combiner_fn: CombinerFunction,
        normalize_weights: bool = False,
    ):
        """Set the filters to be used.

        Args:
            filters: The filters to use. A list of either Filter, or a tuple of the Filter and its kwargs
                e.g. filters=[Filter1, (Filter2, {"kwarg1": val1}), Filter3]
            combiner_fn: A function that takes in the truth/prediction drop probabilities and ignore masks
                from multiple filters and combines them.
            normalize_weights: determines if weights are normalized before being applied to drop probs
        """
        self.filters = [_normalize_filter_input(f) for f in filters]
        self.combiner_fn = combiner_fn
        self.normalize_weights = normalize_weights

    def add_filter(self, filter: Filter, kwargs: dict | None = None):
        """Add a filter to this `FilterCombiner`, possibly with kwargs to use.

        Args:
            filter: The Filter to add.
            kwargs: Optional kwargs that should be used

        Returns:
            The current instance to support chaining.
        """
        self.filters.append((filter, kwargs or {}))
        return self

    def __call__(self, ds: Dataset) -> tuple[FilterOutput, ...]:
        """Call each filter on the dataset and combine their outputs.

        Args:
            ds: The dataset to process.

        Returns:
            A tuple of `FilterOutput`s incorporating all the `filters`s' outputs and the individual ones, in order.
            The first element of the tuple is combined filter output, and the subsequent entries are the outputs of
            individual filters.
        """
        outputs = [f(ds, **kwargs) for f, kwargs in self.filters]
        many = FilterOutput.from_many(outputs, self.combiner_fn, self.normalize_weights)

        return (many, *outputs)

    def drop_annotations(
        self, ds: Dataset, filter_output: FilterOutput, drop_threshold: float, in_place=False
    ) -> Dataset:
        """Drop noisy annotations from the dataset.

        Args:
            ds: The dataset to drop annotations from.
            filter_output: The `FilterOutput` with the probabilities of dropping for each annotatation.
            drop_threshold: The value for drop probability at which or above that annotations are dropped.
            in_place: Whether to drop the annotations on a copy of the dataset (False) or the original (True).

        Returns:
            A dataset with the noisy annotations dropped.

        Note: The `filter_output`'s ignore_mask and weights fields are ignored in this method.
            The probabilities are used outright.
        """
        # TODO: This seemingly has no reason to be a FilterCombiner method? Move elsewhere
        truth_ids_to_drop = filter_output.threshold("truth", "above", drop_threshold).tolist()
        pred_ids_to_drop = filter_output.threshold("preds", "above", drop_threshold).tolist()

        # If we're doing a sweep of dropping annotations and are progressively
        # removing annotations from the same Dataset, we cannot re-drop annotations.
        truth_ids_to_drop = list(set(truth_ids_to_drop).intersection(ann.id for ann in ds.truth.annotations))
        pred_ids_to_drop = list(set(pred_ids_to_drop).intersection(ann.id for ann in ds.preds.annotations))

        new_ds = ds.remove_slice(truth_ids=truth_ids_to_drop, pred_ids=pred_ids_to_drop, in_place=in_place)

        return new_ds

    def sweep_thresholds(
        self,
        ds: Dataset,
        filter_output: FilterOutput,
        drop_thresholds: tp.Sequence[float],
        callbacks: tp.Sequence[tp.Callable[[Dataset], tp.Any]],
    ) -> list[list]:
        """Sweep over `drop_thresholds`, drop the annotations, and perform each callback to the thresholded dataset.

        Args:
            ds: The dataset to drop annotations from.
            filter_output: The `FilterOutput` with the probabilities of dropping for each annotatation.
            drop_thresholds: The values for drop probability at which or above that annotations are dropped.
            callbacks: A sequence of functions to perform on the dataset post-filtering.

        Returns:
            The results of the callbacks. Will be a list of lists, with len(callbacks) in the
            first level, len(drop_thresholds) in the second (nested) one.

        Note:
            The `filter_output`'s ignore_mask and weights fields are ignored in this method.
            The probabilities are used outright.

        Note:
            This is a faster, safer way to sweep over thresholds than doing so manually with
            `drop_annotations`. It handles preserving the original dataset while mutating a copy,
            lending to its speedup. Because of this, do not try to retrieve intermediate
            filtered datasets using a callback, as the same dataset copy undergoes thresholding
            and will change unexpectedly.
        """
        # TODO: This seemingly has no reason to be a FilterCombiner method? Move elsewhere
        ds = ds.copy()
        sorted_inds = np.argsort(drop_thresholds)[::-1]
        sorted_results = [[] for _ in range(len(callbacks))]

        # For each drop threshold, filter the dataset and run the callbacks on it.
        for idx in sorted_inds:
            fd = self.drop_annotations(ds, filter_output, drop_thresholds[idx], True)
            for callback, result in zip(callbacks, sorted_results, strict=True):
                result.append(callback(fd))

        np_results = []
        for result in sorted_results:
            np_results.append([None for _ in range(len(result))])

        # Get the results back in the order of `drop_thresholds`.
        for i, idx in enumerate(sorted_inds):
            for np_result, sorted_result in zip(np_results, sorted_results, strict=True):
                np_result[idx] = sorted_result[i]

        return list(np_results)
