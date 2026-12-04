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
"""Functions that can be used by the :class:`colt.combiners.FilterCombiner`'s `combiner_fn`.

The `CombinerFunction` protocol defines the input/output signature. The combiner should
aggregate the individual drop probabilities from multiple filters into a single score.

## Recommendations

CombinerFunctions loosely fall into "fuzzy-OR" or "fuzzy-AND" categories. The fuzzy-OR categories
usually err towards _larger_ composite drop probabilities, and the fuzzy-AND combiners err towards
lower ones.

### Fuzzy OR

* `max_probs` or `softmax_pooling` are safe bets if you don't know what to use
* `probabilistic_sum` if the filters are *independent* of each other and well-calibrated.
    * This has the effect of "inflating" drop probabilities if you have multiple correlated filters.

### Fuzzy AND

* `min_probs` is safe if you want to be maximally conservative with dropping labels.

### Other

* `rank_avg` if you have many (>5) filters.
"""

from __future__ import annotations

import numpy as np
import typing_extensions as tp
from scipy.special import softmax
from scipy.stats import rankdata

if tp.TYPE_CHECKING:
    from colt.types import Array1D, Array2D, BoolArray2D

T = tp.TypeVar("T", bound=np.floating)


class CombinerFunction(tp.Protocol):
    """Interface for :class:`FilterCombiner` `combiner_fn`s that combine annotation drop probabilities."""

    def __call__(
        self,
        drop_probs: Array2D[T],
        ignore_mask: BoolArray2D,
        /,
    ) -> Array1D[T]:
        """Combine the probabilities.

        Args:
            drop_probs: (num_filters, num_annotations) array of drop probabilities.
                These are already weighted, if needed.
            ignore_mask: (num_filters, num_annotations) array to ignore `drop_probs`.

        Returns:
            The combined drop probabilities (num_annotations,).
        """
        ...


def max_probs(drop_probs: Array2D[T], ignore_mask: BoolArray2D) -> Array1D[T]:
    """Take the maximum across many `FilterOutput` probabilities.

    Args:
        drop_probs: The drop probabilities.
        ignore_mask: The ignore mask corresponding to the probabilites.

    Returns:
        The combined probabilities.
    """
    drop_probs[ignore_mask] = 0.0
    return np.max(drop_probs, axis=1)


def min_probs(drop_probs: Array2D[T], ignore_mask: BoolArray2D) -> Array1D[T]:
    """Take the minimum across many `FilterOutput` probabilities.

    Args:
        drop_probs: The drop probabilities.
        ignore_mask: The ignore mask corresponding to the probabilites.

    Returns:
        The combined probabilities.
    """
    drop_probs[ignore_mask] = 1.0
    return np.min(drop_probs, axis=1)


def probabilistic_sum(drop_probs: Array2D[T], ignore_mask: BoolArray2D) -> Array1D[T]:
    """Calculate the Probabilistic Sum across many `FilterOutput` probabilities.

    Args:
        drop_probs: the drop probabilities.
        ignore_mask: the ignore_mask corresponding to the probabitlites.

    Returns:
        the combined probabilities.
    """
    drop_probs[ignore_mask] = 0
    return 1 - np.prod(1 - drop_probs, axis=1)


def softmax_pooling(drop_probs: Array2D[T], ignore_mask: BoolArray2D) -> Array1D[T]:
    """Softmax pooling combiner function.

    Args:
        drop_probs: the drop probabilities (shape NxF)
        ignore_mask: the ignore_mask corresponding to the probabitlites.

    Returns:
        the combined probabilities.
    """
    # Mask out ignored entries with negative infinity s.t. there softmax probabilities are 0.
    softmax_probs = softmax(np.where(ignore_mask, -np.inf, drop_probs), axis=1)
    # If we have a sample that is masked out from every filter, then the softmax probabilities will be NaN.
    #  We will replace them with 0.
    softmax_array = np.nan_to_num(softmax_probs)
    drop_probs[ignore_mask] = 0

    # equiv. to (drop_probs * softmax_array).sum(axis=1)
    return np.vecdot(drop_probs, softmax_array, axis=1)


def rank_avg(drop_probs: Array2D[np.floating], ignore_mask: BoolArray2D) -> Array1D[np.floating]:
    """Ensemble by rank averaging.

    This is only recommended if you have many filters (at least 5).

    Args:
        drop_probs: Array of multiple fitler's drop probabilities, shape (n_samples, n_filters)
        ignore_mask: Array of multiple filter's ignore masks, shape (n_samples, n_filters)

    Returns:
        array of shape (n_samples,) with averaged ranks normalized to [0,1]
    """
    drop_probs[ignore_mask] = 0

    # Assign ranks to each filter's drop probabilities
    ranks = rankdata(drop_probs, axis=1)
    # Average ranks across filters
    avg_ranks = ranks.mean(axis=0)

    # this will happen in one of 2 cases
    # 1. Only one filter was passed to it
    # 2. everything was masked in ignore mask
    # in these cases we just send back the max
    # since if 1 filter it would be max anyway
    # and if all masked then it will be all 0
    if avg_ranks.max() == avg_ranks.min():
        return np.max(drop_probs, axis=1)

    # Min-max normalize ranks to be in [0, 1]
    rank_vector = (avg_ranks - avg_ranks.min()) / np.ptp(avg_ranks)
    return np.dot(drop_probs, rank_vector)
