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
"""Module to store the dataset_lru_cache decorator."""

from __future__ import annotations

import warnings
from functools import wraps

import typing_extensions as tp

if tp.TYPE_CHECKING:
    from colt.data import Dataset

__all__ = ("dataset_lru_cache",)


def dataset_lru_cache(maxsize=128, on_truth: bool = False, on_preds: bool = False):
    """Cache results from calling a function that operates on a :class:`colt.data.Dataset`.

    Example:
        ```python
        from colt.data.utils import dataset_lru_cache

        @dataset_lru_cache()
        def my_function(dataset: Dataset, foo, bar): ...
        ```

    Args:
        maxsize: Maximum number of calls to cache.
        on_truth: Whether to cache based on the dataset's GT annotations.
            Enable if you won't be changing the GT annotations.
        on_preds: Whether to cache based on the dataset's predictions.
            Enable if you won't be changing the predicions.

    Notes:
        The first argument to the wrapped function must be a :class:`colt.data.Dataset`.
    """
    if not (on_truth or on_preds):
        warnings.warn(
            "Using `dataset_lru_cache` without specifying cache key (on_truth or on_preds). This is a no-op.",
            UserWarning,
            stacklevel=2,
        )

    def decorator(func):
        cache = {}
        order = []

        @wraps(func)
        def wrapper(ds: Dataset, *args, **kwargs):
            if on_truth and not on_preds:
                key = ds._truth_hash()
            elif not on_truth and on_preds:
                key = ds._preds_hash()
            elif on_truth and on_preds:
                key = hash(ds)
            else:
                return func(ds, *args, **kwargs)

            if key in cache:
                # Move key to the end to mark it as recently used
                order.remove(key)
                order.append(key)
                return cache[key]

            # Compute result
            result = func(ds, *args, **kwargs)
            cache[key] = result
            order.append(key)

            # Enforce maxsize
            if len(order) > maxsize:
                oldest_key = order.pop(0)
                del cache[oldest_key]

            return result

        return wrapper

    return decorator
