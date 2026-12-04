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
from numpy import allclose
from numpy import testing as nptest

from colt.combiners import FilterCombiner, max_probs, probabilistic_sum, rank_avg, softmax_pooling
from colt.filters.confidence_filter import ConfidenceFilter, min_max_norm
from colt.filters.similarity_filter import BaselineSimilarityFilter


def test_max_probs_combiner(synthetic_dataset_full, synthetic_dataset_full_pred_embeddings, snapshot):
    conf_filter = ConfidenceFilter(normalize=min_max_norm)
    filter_ = FilterCombiner([conf_filter], max_probs)
    outputs = filter_(synthetic_dataset_full)
    direct_output = conf_filter(synthetic_dataset_full)

    # since only one filter, the combined and individual filter output must be the same
    assert (outputs[0].pred_drop_prob == outputs[1].pred_drop_prob).all()

    # ensure individual filter output is the same as if didn't use the FilterCombiner
    assert outputs[1].truth_ignore_mask.all()
    assert (outputs[1].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (outputs[1].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # Test Ensemble
    simf_filter = BaselineSimilarityFilter(None, None)
    filter_ensemble = FilterCombiner(
        [(simf_filter, {"cached_embed": synthetic_dataset_full_pred_embeddings}), conf_filter], max_probs
    )
    ensemble_outputs = filter_ensemble(synthetic_dataset_full)

    # ensure the 2nd individual filter output is the same as if didn't use the FilterCombiner
    assert ensemble_outputs[2].truth_ignore_mask.all()
    assert (ensemble_outputs[2].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (ensemble_outputs[2].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # check ensembled/combined output
    assert ensemble_outputs[0].truth_drop_prob.sum() == 0  # these filters only act on predictions
    assert (ensemble_outputs[0].pred_drop_prob == snapshot).all()


def test_probabilistic_sum_combiner(synthetic_dataset_full, synthetic_dataset_full_pred_embeddings, snapshot):
    conf_filter = ConfidenceFilter(normalize=min_max_norm)
    filter = FilterCombiner([conf_filter], probabilistic_sum)
    outputs = filter(synthetic_dataset_full)
    direct_output = conf_filter(synthetic_dataset_full)

    # since only one filter, the combined and individual filter output must be the same
    assert allclose(outputs[0].pred_drop_prob, outputs[1].pred_drop_prob)  # allclose() to pass small rounding errors

    # ensure individual filter output is the same as if didn't use the FilterCombiner
    assert outputs[1].truth_ignore_mask.all()
    assert (outputs[1].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (outputs[1].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # Test Ensemble
    simf_filter = BaselineSimilarityFilter(None, None)
    filter_ensemble = FilterCombiner(
        [(simf_filter, {"cached_embed": synthetic_dataset_full_pred_embeddings}), conf_filter], probabilistic_sum
    )
    ensemble_outputs = filter_ensemble(synthetic_dataset_full)

    # ensure the 2nd individual filter output is the same as if didn't use the FilterCombiner
    assert ensemble_outputs[2].truth_ignore_mask.all()
    assert (ensemble_outputs[2].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (ensemble_outputs[2].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # check ensembled/combined output
    assert ensemble_outputs[0].truth_drop_prob.sum() == 0  # these filters only act on predictions
    assert (ensemble_outputs[0].pred_drop_prob == snapshot).all()


def test_rank_avg_combiner(synthetic_dataset_full, synthetic_dataset_full_pred_embeddings, snapshot):
    conf_filter = ConfidenceFilter(normalize=min_max_norm)
    filter = FilterCombiner([conf_filter], rank_avg)
    outputs = filter(synthetic_dataset_full)
    direct_output = conf_filter(synthetic_dataset_full)

    # since only one filter, the combined and individual filter output must be the same
    nptest.assert_allclose(outputs[0].pred_drop_prob, outputs[1].pred_drop_prob)

    # ensure individual filter output is the same as if didn't use the FilterCombiner
    assert outputs[1].truth_ignore_mask.all()
    assert (outputs[1].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (outputs[1].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # Test Ensemble
    simf_filter = BaselineSimilarityFilter(None, None)
    filter_ensemble = FilterCombiner(
        [(simf_filter, {"cached_embed": synthetic_dataset_full_pred_embeddings}), conf_filter], rank_avg
    )
    ensemble_outputs = filter_ensemble(synthetic_dataset_full)

    # ensure the 2nd individual filter output is the same as if didn't use the FilterCombiner
    assert ensemble_outputs[2].truth_ignore_mask.all()
    assert (ensemble_outputs[2].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (ensemble_outputs[2].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # check ensembled/combined output
    assert ensemble_outputs[0].truth_drop_prob.sum() == 0  # these filters only act on predictions
    assert (ensemble_outputs[0].pred_drop_prob == snapshot).all()


def test_softmax_pooling_combiner(synthetic_dataset_full, synthetic_dataset_full_pred_embeddings, snapshot):
    conf_filter = ConfidenceFilter(normalize=min_max_norm)
    filter = FilterCombiner([conf_filter], softmax_pooling)
    outputs = filter(synthetic_dataset_full)
    direct_output = conf_filter(synthetic_dataset_full)

    # since only one filter, the combined and individual filter output must be the same
    nptest.assert_allclose(outputs[0].pred_drop_prob, outputs[1].pred_drop_prob)

    # ensure individual filter output is the same as if didn't use the FilterCombiner
    assert outputs[1].truth_ignore_mask.all()
    assert (outputs[1].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (outputs[1].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # Test Ensemble
    simf_filter = BaselineSimilarityFilter(None, None)
    filter_ensemble = FilterCombiner(
        [(simf_filter, {"cached_embed": synthetic_dataset_full_pred_embeddings}), conf_filter], softmax_pooling
    )
    ensemble_outputs = filter_ensemble(synthetic_dataset_full)

    # ensure the 2nd individual filter output is the same as if didn't use the FilterCombiner
    assert ensemble_outputs[2].truth_ignore_mask.all()
    assert (ensemble_outputs[2].pred_drop_prob == direct_output.pred_drop_prob).all()
    assert (ensemble_outputs[2].pred_ignore_mask == direct_output.pred_ignore_mask).all()

    # check ensembled/combined output
    assert ensemble_outputs[0].truth_drop_prob.sum() == 0  # these filters only act on predictions
    assert (ensemble_outputs[0].pred_drop_prob == snapshot).all()
