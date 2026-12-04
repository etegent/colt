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
"""Algorithms and embedding distance tools for the sparsity-focused SimilarityFilter.

## Filters

This module exports the `SimilarityFilter` and its facades. These utilize algorithms that act on embeddings of
predictions and ground truth to decide which samples should be dropped. Currently, only reported false positives
are acted upon.

The `SimilarityFilter` is highly customizable, and so facades of it exist to provide off-the-shelf configurations.
Currently, only the `BaselineSimilarityFilter` is provided. A full configuration for the `SimilarityFilter` will
include::

* `model`: An embedding model,
* `get_dataloader`: A dataloader factory to load predictions and ground truth boxes into Tensors
* `similarity_algorithm`: The algorithm to compute drop probabilities over samples using the embeddings.
* `process_embedding`: An (optional) function to normalize or otherwise post-process embeddings before they are passed
                       to the `similarity_algorithm`.

The main idea for all configurations of the `SimilarityFilter` is that reported false positives that have similar
embeddings to reported true positives or ground truth are likely erroneous, and may be caused by missing GT. The more
similar they are, the higher the drop probability.

## Other modules

More similarity algorithms can be found in `colt.filters.similarity_filter.similarity_algorithms`. Helper
functions for working with embeddings can be found in `colt.filters.similarity_filter.distance_tools`.
"""

__all__ = (
    "distance_tools",
    "SimilarityFilter",
    "AblationSimilarityFilter",
    "BaselineSimilarityFilter",
    "CountKNN",
    "DistanceToTP",
    "SimilarityAlgorithm",
    "SimilarityAlgorithmReturn",
    "SupervisedClassifier",
)

from . import distance_tools as distance_tools
from .base import SimilarityFilter as SimilarityFilter
from .defaults import AblationSimilarityFilter as AblationSimilarityFilter
from .defaults import BaselineSimilarityFilter as BaselineSimilarityFilter
from .similarity_algorithms import CountKNN as CountKNN
from .similarity_algorithms import DistanceToTP as DistanceToTP
from .similarity_algorithms import SimilarityAlgorithm as SimilarityAlgorithm
from .similarity_algorithms import SimilarityAlgorithmReturn as SimilarityAlgorithmReturn
from .similarity_algorithms import SupervisedClassifier as SupervisedClassifier
