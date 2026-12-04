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
"""Data structures for the output of Filters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import typing_extensions as tp
from sklearn.preprocessing import normalize

if TYPE_CHECKING:
    from colt.combiners import CombinerFunction
    from colt.types import BoolArray1D, BoolArray2D, FloatArray1D, FloatArray2D, IntArray1D


@dataclass
class FilterOutput:
    """Structure to hold information from the result of a filter.

    For a dataset with N ground truth and M predicted annotations, the structure
    stores drop probabilities, ignore masks, weightings, and metadata for the ground
    truth and predicted annotations as parallel arrays.
    """

    truth_ids: IntArray1D
    """Int Array of shape(N, ) with the id of each ground truth annotation."""
    pred_ids: IntArray1D
    """Int Array of shape(M, ) with the id of each predicted annotation."""
    truth_drop_prob: FloatArray1D
    """Float Array of shape (N,) with the calculated probability of dropping each ground truth annotation."""
    pred_drop_prob: FloatArray1D
    """Float Array of shape (M,) with the calculated probability of dropping each predicted annotation."""
    truth_ignore_mask: BoolArray1D | None = None
    """Bool Array of shape (N,) with a `True` for ground truth annotations for which this filter has no contribution.

    I.e., if truth_ignore_mask[i] == True, then downstream evaluation should ignore `truth_drop_prob[i]`.

    This field may not be present, in which case `truth_ignore_mask` is interpreted as `False`
    for every ground truth annotation.
    """
    pred_ignore_mask: BoolArray1D | None = None
    """Bool Array of shape (M,) with a `True` for predicted annotations for which this filter has no contribution.

    I.e., if pred_ignore_mask[i] == True, then downstream evaluation should ignore `pred_drop_prob[i]`.

    This field may not be present, in which case `pred_ignore_mask` is interpreted as `False`
    for every predicted annotation.
    """
    truth_weights: npt.ArrayLike | None = None
    """Arraylike (i.e., a scalar or an array broadcastable to (N,)) with the 'applicability' of this Filter's output.

    This field may not be present, in which case `truth_weights` is equivalent to 1. If provided, can provide additional
    context to downstream combination and evaluation about the relative applicability of the filter output.
    """
    pred_weights: npt.ArrayLike | None = None
    """Arraylike (i.e., a scalar or an array broadcastable to (M,)) with the 'applicability' of this Filter's output.

    This field may not be present, in which case `pred_weights` is equivalent to 1. If provided, can provide additional
    context to downstream combination and evaluation about the relative applicability of the filter output.
    """
    metadata: dict = field(default_factory=dict)
    """Additional unstructured metadata output by the Filter, primarily for logging or debugging purposes."""

    def __post_init__(self):
        """Cast the `None` fields to arrays that are shaped like everything else."""
        self._is_in_order = False

        truth_shape = self.truth_ids.shape
        pred_shape = self.pred_ids.shape

        if self.truth_ignore_mask is None:
            self.truth_ignore_mask = np.zeros_like(self.truth_ids, dtype=np.bool_)
        elif (truth_mask_shape := self.truth_ignore_mask.shape) != truth_shape:
            msg = f"Incompatible shapes. Truth data had shape {truth_shape}; mask had shape {truth_mask_shape}"
            raise ValueError(msg)

        if self.pred_ignore_mask is None:
            self.pred_ignore_mask = np.zeros_like(self.pred_ids, dtype=np.bool_)
        elif (pred_mask_shape := self.pred_ignore_mask.shape) != pred_shape:
            msg = f"Incompatible shapes. Prediction data had shape {pred_shape}; mask had shape {pred_mask_shape}"
            raise ValueError(msg)

        if self.truth_weights is None:
            self.truth_weights = [1]
        self.truth_weights = np.asarray(self.truth_weights)
        if len(self.truth_weights) == 1:
            self.truth_weights = np.ones_like(self.truth_ids, dtype=np.float32) * self.truth_weights
        elif (truth_weight_shape := self.truth_weights.shape) != truth_shape:
            msg = f"Incompatible shapes. Truth data had shape {truth_shape}; weights had shape {truth_weight_shape}"
            raise ValueError(msg)

        if self.pred_weights is None:
            self.pred_weights = [1]
        self.pred_weights = np.asarray(self.pred_weights)
        if len(self.pred_weights) == 1:
            self.pred_weights = np.ones_like(self.pred_ids, dtype=np.float32) * self.pred_weights
        elif (pred_weight_shape := self.pred_weights.shape) != pred_shape:
            msg = f"Incompatible shapes. Prediction data had shape {pred_shape}; weights had shape {pred_weight_shape}"
            raise ValueError(msg)

        self._put_in_order()

    def _put_in_order(self):
        """Put all fields in sorted order based on the annotation ids."""
        if self._is_in_order:
            return

        sorted_truth_indices = np.argsort(self.truth_ids)
        # These three are simple enough
        self.truth_ids = self.truth_ids[sorted_truth_indices]
        self.truth_drop_prob = self.truth_drop_prob[sorted_truth_indices]
        self.truth_ignore_mask = self.truth_ignore_mask[sorted_truth_indices]  # type: ignore[reportOptionalSubscript]
        self.truth_weights = self.truth_weights[sorted_truth_indices]  # type: ignore[reportOptionalSubscript]

        sorted_pred_indices = np.argsort(self.pred_ids)
        self.pred_ids = self.pred_ids[sorted_pred_indices]
        self.pred_drop_prob = self.pred_drop_prob[sorted_pred_indices]
        self.pred_ignore_mask = self.pred_ignore_mask[sorted_pred_indices]  # type: ignore[reportOptionalSubscript]
        self.pred_weights = self.pred_weights[sorted_pred_indices]  # type: ignore[reportOptionalSubscript]

        self._is_in_order = True

    def threshold(
        self,
        ann_type: tp.Literal["truth", "preds"],
        mode: tp.Literal["above", "below"],
        val: float,
        ignore: bool = False,
    ) -> IntArray1D:
        """Get the annotations whose probability is above or below a certain value.

        Args:
            ann_type: Whether to threshold on ground truth or predicted annotations.
            mode: Whether returned annotations' probabilities are at and above or at and below `val`.
            val: The value to threshold on.
            ignore: Whether to discard annotations that were ignored by the filter that produced this output.

        Returns:
            Array of annotation ids.
        """
        if not self._is_in_order:
            self._put_in_order()

        if ann_type == "truth":
            ann_ids = self.truth_ids
            probs = self.truth_drop_prob
            ignore_mask = self.truth_ignore_mask
        else:
            ann_ids = self.pred_ids
            probs = self.pred_drop_prob
            ignore_mask = self.pred_ignore_mask

        op = np.greater if mode == "above" else np.less

        if not ignore:
            return ann_ids[op(probs, val)]

        probs = probs[~ignore_mask]  # type: ignore[reportOptionalSubscript]
        ann_ids = ann_ids[~ignore_mask]  # type: ignore[reportOptionalSubscript]

        return ann_ids[op(probs, val)]

    def quantile(
        self,
        ann_type: tp.Literal["truth", "preds"],
        mode: tp.Literal["above", "below"],
        p: float,
        ignore: bool = False,
    ) -> IntArray1D:
        """Get the annotations whose probabilities correspond to a given quantile.

        Args:
            ann_type: Whether to threshold on ground truth or predicted annotations.
            mode: Whether returned annotations' probabilities are at and above or at and below `p`.
            p: The percentile to use.
            ignore: Whether to discard annotations that were ignored by the filter that produced this output.

        Returns:
            Array of annotation ids.
        """
        if not self._is_in_order:
            self._put_in_order()

        if ann_type == "truth":
            ann_ids = self.truth_ids
            probs = self.truth_drop_prob
            ignore_mask = self.truth_ignore_mask
        else:
            ann_ids = self.pred_ids
            probs = self.pred_drop_prob
            ignore_mask = self.pred_ignore_mask

        op = np.greater if mode == "above" else np.less

        val = np.quantile(probs, p)

        if not ignore:
            return ann_ids[op(probs, val)]

        probs = probs[~ignore_mask]  # type: ignore[reportOptionalSubscript]
        ann_ids = ann_ids[~ignore_mask]  # type: ignore[reportOptionalSubscript]

        return ann_ids[op(probs, val)]

    @classmethod
    def from_many(
        cls, outputs: tp.Sequence[tp.Self], combiner_fn: CombinerFunction, normalize_weights: bool = False
    ) -> tp.Self:
        """Create a new `FilterOutput` from a list of them.

        Args:
            outputs: The list of filter outputs.
            combiner_fn: The function to aggregate the drop probabilities.
            normalize_weights: determines if weights are normalized before being applied to drop probs

        Returns:
            A `FilterOutput` with all individual outputs aggregated.
        """
        # Each of these is a 2D array, shape (num_labels, num_filters).
        truth_drop_probs: FloatArray2D = concatenate_filter_outputs(outputs, "truth_drop_prob")
        truth_ignore_mask: BoolArray2D = concatenate_filter_outputs(outputs, "truth_ignore_mask")
        truth_weights: FloatArray2D = concatenate_filter_outputs(outputs, "truth_weights")

        pred_drop_probs: FloatArray2D = concatenate_filter_outputs(outputs, "pred_drop_prob")
        pred_ignore_mask: BoolArray2D = concatenate_filter_outputs(outputs, "pred_ignore_mask")
        pred_weights: FloatArray2D = concatenate_filter_outputs(outputs, "pred_weights")

        # l1 norm so all weights sum to 1
        if normalize_weights:
            truth_weights = normalize(truth_weights, norm="l1")
            pred_weights = normalize(pred_weights, norm="l1")

        truth_drop_probs *= truth_weights
        pred_drop_probs *= pred_weights

        new_truth_drop_probs = combiner_fn(truth_drop_probs, truth_ignore_mask)
        new_pred_drop_probs = combiner_fn(pred_drop_probs, pred_ignore_mask)

        # Since each filters' fields are sorted by id, this will work
        truth_ids = outputs[0].truth_ids
        pred_ids = outputs[0].pred_ids

        return cls(
            truth_ids,
            pred_ids,
            new_truth_drop_probs,
            new_pred_drop_probs,
        )


def concatenate_filter_outputs(
    filter_outputs: tp.Sequence[FilterOutput],
    field: tp.Literal[
        "truth_drop_prob", "pred_drop_prob", "truth_ignore_mask", "pred_ignore_mask", "truth_weights", "pred_weights"
    ] = "truth_drop_prob",
) -> np.ndarray:
    """Concatenate all values of a given field from a sequence of filter outputs.

    Args:
        filter_outputs: The sequence of `FilterOutput`s.
        field: The `FilterOutput`'s field to access.

    Returns:
        (num_annotations, num_filters) array.
    """
    # TODO: It's possible that different filters only return a subset of IDs for the truth/annotations.
    #  It isn't actually required by the spec so we should handle that scenario by "infilling" for
    #  missing truth/annotations with ignored entries.
    data: list[npt.ArrayLike] = []
    for fo in filter_outputs:
        if not fo._is_in_order:
            fo._put_in_order()
        try:
            this_data = getattr(fo, field)
        except KeyError:
            msg = f"Attempted access of field: `{field}` that does not exist for "
            f"`FilterOutput` with metadata: {fo.metadata}."
            raise ValueError(msg) from None

        data.append(this_data)

    return np.column_stack(data)
