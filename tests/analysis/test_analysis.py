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
import numpy as np

from colt._testing.synthetic_data import generate_pred_embeddings
from colt.analysis import beta_from_mean, fas_truth_and_pred, make_sparse_datasets, sparsity_truth_dataframe
from colt.filters import BaselineSimilarityFilter
from colt.filters.similarity_filter.defaults import baseline_algorithm
from colt.filters.similarity_filter.distance_tools import no_norm


def test_make_sparse_datasets(synthetic_dataset_full):
    noisy_datasets = make_sparse_datasets(synthetic_dataset_full, means=[0.1], seeds=(1, 2))
    # check metadata
    assert noisy_datasets[0]["sparsity_mean"] == 0.1
    assert noisy_datasets[0]["sample"][-1] == 1
    assert noisy_datasets[1]["sparsity_mean"] == 0.1
    assert noisy_datasets[1]["sample"][-1] == 2
    # check datasets
    assert len(noisy_datasets[0]["dataset"][-1].truth.annotations) < len(synthetic_dataset_full.truth.annotations)
    assert len(noisy_datasets[1]["dataset"][-1].truth.annotations) < len(synthetic_dataset_full.truth.annotations)


def test_beta_from_mean():
    a, b = beta_from_mean(0.1, 100)
    assert a == 10
    assert b == 90


def test_sparsity_truth_dataframe(synthetic_dataset_one_category):
    noisy_ds = make_sparse_datasets(synthetic_dataset_one_category, means=[0.5], seeds=(1, 2))[0]["dataset"][-1]
    baseline_algorithm.normalize_distances = no_norm
    cached_embeddings = generate_pred_embeddings(noisy_ds)

    filter = BaselineSimilarityFilter(None, None, baseline_algorithm)
    fo = filter(noisy_ds, cached_embed=cached_embeddings)

    # synthetic_dataset_full doesn't have any false alarms to begin with
    df = sparsity_truth_dataframe(fo, synthetic_dataset_one_category, noisy_ds)
    assert df.pred_label.nunique() == 1

    assert (df.pred_id == fo.pred_ids[~fo.pred_drop_prob.isna()]).all()
    assert (df.drop_prob == fo.pred_drop_prob[~fo.pred_drop_prob.isna()]).all()
    assert set(df.confidence).issubset(
        [ann.metadata["score"] for ann in synthetic_dataset_one_category.preds.annotations]
    )


def test_fas_truth_and_pred(synthetic_dataset_full):
    # Need to remove a truth with only one true postive and no false alarms to create one pseudo FA
    sparse_truth_img_id = synthetic_dataset_full.truth.images[2].id
    # only one prediction in this image
    sparse_truth_ann_id = synthetic_dataset_full.truth.get_annotations_by_image(sparse_truth_img_id)[0].id
    # these predictions are perfect,
    # so we know there is a prediction on this truth target, which will now be a false alarm
    pseudo_fa_id = synthetic_dataset_full.preds.get_annotations_by_image(sparse_truth_img_id)[0].id
    # remove the truth to create a pseudo false alarm
    noisy_ds = synthetic_dataset_full.remove_slice(truth_ids=[sparse_truth_ann_id])
    noisy_ds.associate()

    # make truth array to check against
    truth = np.zeros_like(noisy_ds.get_FAs())
    truth[pseudo_fa_id == noisy_ds.get_FAs()] = 1

    baseline_algorithm.normalize_distances = no_norm
    cached_embeddings = generate_pred_embeddings(synthetic_dataset_full)
    filter = BaselineSimilarityFilter(None, None, baseline_algorithm)
    fo = filter(noisy_ds, cached_embed=cached_embeddings)

    truth_we_are_testing, _drop_probs = fas_truth_and_pred(fo, synthetic_dataset_full, noisy_ds)
    assert (truth == truth_we_are_testing).all()
