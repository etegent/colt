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
"""Base class for all filters in COLT."""

from __future__ import annotations

from abc import ABC, abstractmethod

import typing_extensions as tp
from matplotlib.axes import Axes
from matplotlib.figure import Figure

if tp.TYPE_CHECKING:
    from colt.data import Dataset
    from colt.data.coco import ImageSpec

    from .filter_output import FilterOutput


class Filter(ABC):
    """The base class for a COLT filter.

    Principally, filters assign a drop probability to some or all of the GT and prediction annotations in a dataset.

    In addition to outputing drop probabilities, filters can also express two extra pieces of information associated
    with each label:

    1. A weight for that drop probability (a kind of "confidence" in the drop probability output), and
    2. A flag to indicate that the filter "ignored" that label.

    The weight (expressed as the `{truth,pred}_weights` array in the `FilterOutput`) allows filter to express their
    belief in the expressed drop probability relative to other filters. For instance, a mature, highly-relevant filter
    could have a high weight (e.g., 1.5), whereas an experimental filter, or one that is not directly applicable may
    have a lower weight (e.g., 0.2). The default weight is 1. Filters can also provide a weighting per-label if they so
    choose.

    The ignore flag (captured in `{truth,pred}_ignore_mask`) provides a mechansim for filters to specify a subset of
    labels that they are speaking on. This allows for filters to distinguish between "drop with 0 probability" and
    "no comment". Many filters in COLT only act on predictions, or only on reported false positive predictions. For
    these filters, the ignore mask is thus highly relevant.

    Filters can also return arbitrary metadata for a given application to a dataset, usually for logging or debugging
    purposes.
    """

    @abstractmethod
    def __call__(self, ds: Dataset, /) -> FilterOutput:
        """Apply the filter to the datsaet.

        Args:
            ds: The dataset to filter.

        Returns:
            The output for the filter.
        """
        msg = "Filters must implement __call__."
        raise NotImplementedError(msg)

    def plot_sample(
        self, ds: Dataset, filter_output: FilterOutput, img: ImageSpec, thresh: float
    ) -> tuple[Figure, Axes]:
        """Plot the effects of applying this filter.

        Args:
            ds: The dataset to use for plotting.
            filter_output: The filter's output.
            img: The image to plot.
            thresh: The probabilty at or above which annotations are marked as droppped in the image.

        Returns:
            The `Figure` and `Axes` onto which the plot was drawn.
        """
        msg = "plot_sample is not implemented."
        raise NotImplementedError(msg)
