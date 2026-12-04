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
import math

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from colt._testing.synthetic_data import generate_pred_embeddings
from colt.filters import (
    CategoryFilter,
    CleanlabClassificationFilter,
    CleanlabDetectionFilter,
    ConfidenceFilter,
    DonutFilter,
    GroupedFAFilter,
    SimilarityFilter,
)
from colt.filters.classification_embedding_filter import ClassificationEmbeddingFilter
from colt.filters.confidence_filter import mmad_standardize, sigmoid
from colt.filters.similarity_filter.defaults import baseline_algorithm


def test_donut_filter(synthetic_dataset_full, snapshot):
    donut_filter = DonutFilter(80)

    output_1 = donut_filter(synthetic_dataset_full)
    assert vars(output_1) == snapshot

    # Ensure that running the filter again results in no changes
    filtered_indices = np.where(output_1.pred_drop_prob == donut_filter.prob)
    filtered_ids = output_1.pred_ids[filtered_indices]

    remaining_ids = [p.id for p in synthetic_dataset_full.preds.annotations if p.id not in filtered_ids]

    clean_ds = synthetic_dataset_full.slice(pred_ids=remaining_ids)
    clean_ds.associate()

    output_2 = donut_filter(clean_ds)

    second_pass_filtered_indices = np.flatnonzero(output_2.pred_drop_prob)
    second_pass_filtered_ids = output_2.pred_ids[second_pass_filtered_indices]

    assert len(second_pass_filtered_ids) == 0, (
        f"Expected 0 items filtered, but IDs {second_pass_filtered_ids} were filtered!"
    )


def test_fa_grouping_filter(synthetic_dataset_full, snapshot):
    fa_grouping_filter = GroupedFAFilter(10)
    pred_ids = [p.id for p in synthetic_dataset_full.preds.annotations[:100]]
    ds = synthetic_dataset_full.slice(pred_ids=pred_ids)
    assert vars(fa_grouping_filter(ds)) == snapshot


def test_category_filter(synthetic_dataset_full, snapshot):
    category_filter = CategoryFilter(10)
    ds = synthetic_dataset_full.copy()
    ds.preds.annotations[0].category_id = 2
    ds.preds._reset_indices()
    ds._reload()
    assert vars(category_filter(ds)) == snapshot


# Still doesn't use synthetic tests since it needs to open a real image--will have to synthetically generate these asp
def test_clip_similarity_filter(synthetic_dataset_one_category):
    torch = pytest.importorskip("torch")
    _ = pytest.importorskip("clip", reason="clip optional dependencies not installed.")

    baseline_algorithm.normalize_distances = lambda x: x

    clip_filter = SimilarityFilter(
        model=None,
        get_dataloader=None,
        similarity_algorithm=baseline_algorithm,
    )

    # Removing the first 5 ground truth
    synthetic_dataset_one_category.slice(
        truth_ids=[ann.id for ann in synthetic_dataset_one_category.truth.annotations[5:]], in_place=True
    )

    # seed torch
    torch.manual_seed(42)
    cached_embeddings = generate_pred_embeddings(synthetic_dataset_one_category)

    # since the synthetic data will have same embeddings for truth and pred we need to manually change this to simulate
    # a calculated embedding for a FP
    cached_embeddings[:5] -= 0.12345
    fo = clip_filter(synthetic_dataset_one_category, cached_embed=cached_embeddings)
    # ensure only the FA have drop
    assert (fo.pred_drop_prob[:5] > 0).all()

    # non FA should not have a drop prob
    assert math.isnan(fo.pred_drop_prob[6])


def test_confidence_filter(synthetic_dataset_full, snapshot):
    filter_ = ConfidenceFilter(mmad_standardize, sigmoid)
    fo = filter_(synthetic_dataset_full)
    assert np.all(fo.pred_drop_prob == snapshot)
    assert fo.truth_drop_prob.sum() == 0


def test_cleanlab_filter_detection(synthetic_dataset_full, snapshot):
    cleanlab_filter = CleanlabDetectionFilter()
    assert vars(cleanlab_filter(synthetic_dataset_full)) == snapshot


def test_cleanlab_filter_classification(synthetic_dataset_full, snapshot):
    cleanlab_filter = CleanlabClassificationFilter()
    output = cleanlab_filter(synthetic_dataset_full)
    filtered_indices = np.flatnonzero(output.truth_drop_prob > 0.7)
    filtered_ids = output.truth_ids[filtered_indices]
    assert np.all(filtered_ids == snapshot)


def test_classification_embedding_filter(
    synthetic_dataset_lite_no_shuffle, synthetic_dataset_lite_no_shuffle_truth_embeddings, snapshot
):
    clf = LogisticRegression(max_iter=100)
    embedding_filter = ClassificationEmbeddingFilter(clf, cv=5)
    filter_output = embedding_filter(
        synthetic_dataset_lite_no_shuffle, synthetic_dataset_lite_no_shuffle_truth_embeddings
    )
    filtered_indices = np.flatnonzero(filter_output.truth_drop_prob > 0.7)
    filtered_ids = filter_output.truth_ids[filtered_indices]
    assert np.all(filtered_ids == snapshot)
