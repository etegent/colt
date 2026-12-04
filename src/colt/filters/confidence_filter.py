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

from collections.abc import Callable

import numpy as np
import scipy
import typing_extensions as tp

from colt.filters import FilterOutput
from colt.filters.base import Filter

if tp.TYPE_CHECKING:
    from colt.data import Dataset


# Normalization Methods
def min_max_norm(x: np.ndarray) -> np.ndarray:
    """Normalize with min-max scaling.

    New range is [0, 1]
    """
    return (x - x.min()) / np.ptp(x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Normalize with sigmoid function.

    New range is [0, 1]
    Alias for scipy sigmoid function.
    """
    return scipy.special.expit(x)


def tanh_0_to_1(x: np.ndarray) -> np.ndarray:
    """Normalize with a transformed hyperbolic tangent function.

    tanh is usually -1 to 1
    New range is [0, 1]
    """
    return (np.tanh(x) + 1) / 2


# Standardization Methods
def mmad_standardize(x: np.ndarray) -> np.ndarray:
    """Standardize with MMAD.

    References:
        https://stefanschmidt.github.io/normalized-median-absolute-deviation.html
        https://doi.org/10.13140/RG.2.2.32799.82088

    Subtract median and divide by median absolute deviation

    Transforms the data to have mean=median
    """
    mad = scipy.stats.median_abs_deviation(x)  # median absolute deviation
    return (x - np.median(x)) / mad


def z_score_standardize(x: np.ndarray) -> np.ndarray:
    """Standardize with Z score.

    Subtract mean and divide by standard deviation.

    Transforms it to have mean=0 and std=1
    """
    return (x - np.mean(x)) / np.std(x)


class ConfidenceFilter(Filter):
    """Filter out false alarm predictions with low confidence."""

    def __init__(
        self,
        standardize: Callable[[np.ndarray], np.ndarray] | None = None,
        normalize: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        """Instantiate the filter.

        Args:
            standardize: Function to transform the mean and standard deviation of a distribution
            normalize: Monotonic function to convert confidence to drop probability.
        """
        self.standardize = standardize if standardize is not None else z_score_standardize
        self.normalize = normalize if normalize is not None else min_max_norm

    def __call__(self, ds: Dataset) -> FilterOutput:
        """Filter false alarm predictions of some Dataset."""
        # only act on false alarms
        ds.associate()
        fa_gc = ds.build_FA_GC()
        fas = ds.get_FAs()

        # get confidences of false alarms
        try:
            confidences = np.array([ann.metadata["score"] for ann in fa_gc.annotations])
        except Exception as e:
            msg = "ConfidenceFilter expects confidences to be stored in CocoAnnotation.metadata['score']"
            raise ValueError(msg) from e

        truth_probs, pred_probs = ds.get_drop_prob_array()

        # assign the false alarm drop probs to the false alarms in the pred_probs array
        FA_mask = np.isin(ds.pred_ids, fas)
        pred_probs[FA_mask] = self.normalize(self.standardize(confidences))

        # ignore truth annotation and TP prediction and drop probabilities
        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
        truth_ignore_mask[:] = True
        pred_ignore_mask[~FA_mask] = True

        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={
                "source_name": "ConfidenceFilter",
                "source_kwargs": {"standardize": self.standardize, "normalize": self.normalize},
            },
        )
