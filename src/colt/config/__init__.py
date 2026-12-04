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
"""Configurations that allows for specification of various colt components.

This module supports use of COLT as an application (e.g., through `colt.cli`). Configs are
python files which provide a `DataConfig` and `FilterConfig` object.

* `DataConfig`: how samples should be associated with one another for purposes of grouping and assigning
                initial true-positive/false-positive/false-negative labels.
* `FilterConfig`: The `Filter` instances to use and a `CombinerFunction` to aggregate their results.
"""

from __future__ import annotations

from dataclasses import dataclass

import typing_extensions as tp

from colt.combiners import CombinerFunction, FilterCombiner
from colt.data import Dataset

from .config_loader import load_colt_cfg

if tp.TYPE_CHECKING:
    from colt.association import AssociationCriteria
    from colt.filters import Filter


__all__ = ("DataConfig", "FilterConfig", "load_colt_cfg")


@dataclass
class DataConfig:
    """Configuration for dataset association."""

    association_threshold: float
    """Threshold for an association, in units returned by `associated_criteria`"""
    association_criteria: AssociationCriteria
    """Function for computing distances between sets of boxes."""
    default_gsd: tp.Sequence = (1.0, 1.0)
    """Default GSD to use in width/height (x/y) for associators that act in alternate units."""
    association_direction: tp.Literal["min", "max", "auto"] = "min"
    """Flag to control if larger ("max") association scores or smaller ones ("min") are better.

    E.g., for an associator that returns IoU or GIoU, this should be "max", as the scores
    represent similarities. For associators that return distances (such as center point distance), this should be
    "min".
    """

    def to_dataset(self, truth, preds) -> Dataset:
        """Build a Dataset using the parameters defined in this DataConfig.

        Args:
            truth: Path to the ground truth JSON file.
            preds: Path to the predictions JSON file.

        Returns:
            A dataset instance constructed from the provided truth and prediction files.
        """
        return Dataset(
            truth,
            preds,
            association_threshold=self.association_threshold,
            association_criteria=self.association_criteria,
            default_gsd=self.default_gsd,
            association_direction=self.association_direction,
        )


@dataclass
class FilterConfig:
    """Configuration for filter combination."""

    filters: tp.Sequence[Filter | tuple[Filter, dict]]
    """A collection of Filters to apply. All filters are independent and may be applied in parallel."""

    combiner_fn: CombinerFunction
    """A method to merge the decisions of multiple filters."""

    def to_filter_combiner(self):
        """Build a :class:`FilterCombiner` from this :class:`FilterConfig`.

        Returns:
            An instantiated filter combiner.
        """
        return FilterCombiner(self.filters, self.combiner_fn)
