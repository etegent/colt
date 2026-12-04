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
"""Functions to ease analysis of sparsity-mitigating filters.

The most useful function from this module are ``sparsity_truth_dataframe`` and ``make_sparse_datasets``.

* ``sparsity_truth_dataframe``: Returns an analysis dataframe where row is a prediction labeled as false positive
  and the columns contain information on that prediction, such as if it is a pseudo-FA or real-FA, assigned drop
  probabilities, and original prediction confidence.
* ``make_sparse_datasets``: Generate a list of NoisyDataset dictionaries corresponding to different strengths and
  seeds of sparsity noise.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from itertools import chain, repeat

import numpy as np
import pandas as pd
import typing_extensions as tp
from sklearn.metrics import roc_auc_score

from colt.association import agglomerative_clustering
from colt.noising import NoisePipeline
from colt.noising.appliers import NoisyDatasetDict, ProbabilisticNoiseApplier, by_cluster
from colt.noising.appliers.dists import BetaDistribution
from colt.noising.noisers import AllNoiser

if tp.TYPE_CHECKING:
    from colt.data import Dataset
    from colt.filters import FilterOutput


class NoisyDatasetWithMean(NoisyDatasetDict):
    """Output of ``make_sparse_dataset``."""

    sparsity_mean: float


# Cluster Sparsity Creation Tools
def make_sparse_datasets(
    dataset: Dataset, means: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5), seeds: Sequence[int] = (1, 2, 3)
) -> list[NoisyDatasetWithMean]:
    """Apply cluster sparsity with drop rates sampled from a Beta distribution defined by mean.

    Default settings create 15 (5 means * 3 seeds) noisy datasets

    Args:
        dataset: The oracle dataset to apply noise to.
        means: The mean drop rate for cluster sparsity (gets converted to Beta distribution's (alpha, beta))
            Default is to apply noise from none -> 50%, with more granularity in the lower regime.
        seeds: Random seeds to use.
            Default is 3 random seeds.

    Returns:
        a list of noisy Datasets of length `len(means)*len(seeds)`
    """
    # get a, b for sampling from beta distribution
    alphas, betas = [], []
    for mean in means:
        a, b = beta_from_mean(mean, 100)
        alphas.append(a)
        betas.append(b)

    # initialize and apply cluster sparsity to the dataset
    applier = ProbabilisticNoiseApplier(
        [AllNoiser()],
        BetaDistribution(alphas, betas),
        per_entity=False,
        by=by_cluster(agglomerative_clustering(1500)),
    )
    applier.set_samples(seeds)
    pl = NoisePipeline(applier)
    noisy_datasets = tp.cast(list[NoisyDatasetWithMean], pl(dataset))

    # add means to noisy_dataset dictionaries
    num_seeds = len(seeds)
    means_dupd = list(chain.from_iterable(repeat(a, num_seeds) for a in means))  # flatten list
    for u, ds in zip(means_dupd, noisy_datasets, strict=False):
        ds["sparsity_mean"] = u

    return noisy_datasets


def beta_from_mean(mean: float, concentration: float):
    """Get the alpha and beta value that describe a beta distribution with given `mean` and `concentration`."""
    if not (0 < mean < 1):
        raise ValueError("Mean must be between 0 and 1")
    if concentration <= 0:
        raise ValueError("Concentration must be > 0")

    alpha = mean * concentration
    beta = (1 - mean) * concentration
    return alpha, beta


# Tools to Evaluate a Sparsity Filter
def sparsity_truth_dataframe(filter_output: FilterOutput, oracle_ds: Dataset, noisy_ds: Dataset) -> pd.DataFrame:
    """Get a dataframe of the truth for each false alarm acted on by some sparsity filter.

    Under sparsity, some false alarm predictions are actually true positives.
    We can get the true identity of the FAs if we have access to the oracle (un-noised) dataset.

    Returns a dataframe with the following info:
        fa_id: The annotation id, which are the same ids as in the prediction Coco.
        drop_prob: The drop probability assigned by a sparsity filter (in the `filter_output`).
        pred_label: The true identity of the prediction. One of {real, pseudo}.
            real = actually a false alarm
            pseudo = false alarm that is actually a TP
        confidence: The prediction confidence stored in the prediction Coco.
        auc: The overall classification performance of the sparsity filter.

    Args:
        filter_output: The filter output from running a sparsity filter on `noisy_ds`.
        oracle_ds: The original, not noisy dataset.
        noisy_ds: The oracle dataset after sparsity noise was applied.

    Returns:
        Dataframe with columns: fa_id, drop_prob, pred_label, confidence, auc
    """
    # Ensure noisy_ds is actually a sparse version of oracle_ds
    suggestion_txt = "Ensure `noisy_ds` is obtained by applying sparsity noise to `oracle_ds`."
    if noisy_ds.preds.annotations != oracle_ds.preds.annotations:
        raise ValueError("`noisy_ds` and `oracle_ds` do not have matching prediction annotations. " + suggestion_txt)

    noisy_ds.associate()
    oracle_ds.associate()

    fa_ids = noisy_ds.get_FAs()
    if not set(fa_ids).issuperset(set(oracle_ds.get_FAs())):
        raise ValueError(
            "The `noisy_ds` false alarms are not a super set of the `oracle_ds` false alarms. " + suggestion_txt
        )

    # Get pseudo false alarms (in truth, 0=real and 1=pseudo)
    truth, drop_probs = fas_truth_and_pred(filter_output, oracle_ds, noisy_ds)

    # get confidences of each prediction
    fa_ids = noisy_ds.get_FAs()
    pred_ids = filter_output.pred_ids[np.isin(filter_output.pred_ids, fa_ids)]
    confidences = [oracle_ds.preds.get_annotation(p_id).metadata["score"] for p_id in pred_ids]

    # get AUC score
    if len(set(truth)) == 1:
        msg = (
            "AUC is NAN because only one class is present the truth array. "
            "Ensure `oracle_ds.preds` has false alarms and `noisy_ds` is actually a sparse version of `oracle_ds`."
        )
        warnings.warn(UserWarning(msg), stacklevel=2)
        auc = np.nan
    else:
        auc = roc_auc_score(truth, drop_probs)

    return pd.DataFrame(
        {
            "pred_id": pred_ids,
            "drop_prob": drop_probs,
            "pred_label": ["real" if label == 0 else "pseudo" for label in truth],
            "confidence": confidences,
            "auc": auc,
        }
    )


def fas_truth_and_pred(
    filter_output: FilterOutput, oracle_ds: Dataset, noisy_ds: Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """Get the true and predicited identities of the false alarms.

    Use to compute a sparsity filter's AUC score, plot ROC curve, precision vs recall curve, etc.

    Notes:
        'true identity' is whether a false alarm is real or pseudo
        'predicted identity' is the drop probability in filter_output. The probability a FA is pseudo.
        'real' = actual FA
        'pseudo' = actually a TP. It is observed as a FA due to a dropped truth label.

    Args:
        filter_output: The filter output from running a sparsity filter on `noisy_ds`.
        oracle_ds: The original, not noisy dataset.
        noisy_ds: The oracle dataset after sparsity noise was applied.

    Returns:
        (NDArray of truth where 0=real 1=pseudo, NDArray of drop probabilities)
        where N = number of false alarms
    """
    noisy_ds.associate()
    oracle_ds.associate()

    # get false alarm prediction ids
    fa_ids = filter_output.pred_ids[~filter_output.pred_ignore_mask]

    # Get pseudo FAs = observed FAs - actual FAs
    # assumes the noisy dataset will always have more false alarms than the oracle dataset (assumes sparsity noise)
    pseudo_fa_ids = list(set(noisy_ds.get_FAs()) - set(oracle_ds.get_FAs()))

    # truth labels (0 = real, 1 = pseudo)
    truth = np.zeros_like(fa_ids)
    truth[np.isin(fa_ids, pseudo_fa_ids)] = 1

    return truth, filter_output.pred_drop_prob[~filter_output.pred_ignore_mask]  # only the FA drop probs
