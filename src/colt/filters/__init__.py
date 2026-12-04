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
"""Filters that assign drop probabilities to predictions and ground truth in a `Dataset`.

Filters are the core of COLT. They seek to assign a drop probability in [0, 1] to some or all of the ground truth
and predicted annotations in a dataset to account for possible label noise. Broadly speaking, filters are designed
to handle one of three types of noise:

* Localization Error: Poorly positioned GT labels
* Classification Error: Mis-classified GT labels
* Sparsity Error: Missing annotations

!!! note

    Currently, only sparsity filters are implemented. Classification filters are being implemented between 26Q3-27Q2.
    Localization filters are targeted for 27Q2-27Q4.

COLT's strategy for accounting for label noise is substractive. Rather than change labels entirely or add new ones,
COLT only _removes_ labels from the `Dataset`, and so filters assign a probability to each label that it should be
excluded from metric calculation. Thus, the goal is to identify a "golden subset" of labels for which there is zero
to low probability that those labels are corrupted or adversely affected by noise. This results in a smaller but more
trustworthy dataset for calculating metrics.
"""

__all__ = (
    "AblationSimilarityFilter",
    "BaseClassificationEmbeddingFilter",
    "BaselineSimilarityFilter",
    "CategoryFilter",
    "ClassificationEmbeddingFilter",
    "CleanlabClassificationFilter",
    "CleanlabDetectionFilter",
    "ConfidenceFilter",
    "DonutFilter",
    "Filter",
    "FilterOutput",
    "GroupedFAFilter",
    "SimilarityFilter",
    "concatenate_filter_outputs",
)

# N.B. These two MUST go before the others to prevent circular import issues.
# isort: off
from .base import Filter
from .filter_output import FilterOutput, concatenate_filter_outputs
# isort: on

from .category_filter import CategoryFilter
from .classification_embedding_filter import BaseClassificationEmbeddingFilter, ClassificationEmbeddingFilter
from .cleanlab_filter import CleanlabClassificationFilter, CleanlabDetectionFilter
from .confidence_filter import ConfidenceFilter
from .donut_filter import DonutFilter
from .grouped_fa_filter import GroupedFAFilter
from .similarity_filter import AblationSimilarityFilter, BaselineSimilarityFilter, SimilarityFilter
