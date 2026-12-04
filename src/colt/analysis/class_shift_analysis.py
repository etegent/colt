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
"""Functions to ease analysis of class-shift-mitigating filters.

The most useful function from this module are ``class_truth_dataframe`` and ``make_class_shifted_datasets``.

* ``class_truth_dataframe``: Returns an analysis dataframe where row is information on and image and the
    columns contain information on that image, such as if it is shifted or real, category ids of each
    dataset (truth, noisy, and predictions), auc score, drop_prob, pred confidence, class_jitter_mean,
    and the seed.
* ``make_class_shifted_datasets``: Generate a list of NoisyDataset dictionaries corresponding to different strengths and
  seeds of class jitter noise.
"""

import copy
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
import typing_extensions as tp
from sklearn.metrics import roc_auc_score

from colt.data import Dataset
from colt.filters import FilterOutput
from colt.noising.appliers import NoisyDatasetDict


class NoisyDatasetWithMean(NoisyDatasetDict):
    """Output of ``make_class_shifted_datasets``."""

    class_jitter_mean: float


# Random Class Selection Tools
def make_class_shifted_datasets(
    dataset: Dataset, means: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5), seeds: Sequence[int] = (1, 2, 3)
) -> list[NoisyDatasetWithMean]:
    """Apply class jitter by randomly selecting a new class based on the error rate (mean).

    Default settings create 15 (5 means * 3 seeds) noisy datasets.

    Args:
        dataset: The oracle dataset to apply noise to. Must have an accessible category list.
        means: The probability that a given sample's class is shifted.
        seeds: Random seeds to use.

    Returns:
        a list of noisy Datasets of length `len(means)*len(seeds)`
    """
    noisy_datasets = []

    all_classes = [cat.id for cat in dataset.truth.categories]
    if len(all_classes) <= 1:
        raise ValueError("Dataset must contain more than 1 class to perform a class shift.")

    sorted_classes = np.array(sorted(all_classes))
    num_classes = len(sorted_classes)

    annos = dataset.truth.annotations
    num_annos = len(annos)

    # map class IDs to indices in `sorted_classes`.
    category_ids = np.fromiter((a.category_id for a in annos), dtype=int, count=len(annos))
    cur_idx = np.searchsorted(sorted_classes, category_ids)

    for mean in means:
        for seed in seeds:
            # Set seed for reproducibility
            rng = np.random.default_rng(seed)

            # Generate a list of the new category id's that could be applied.
            #  Select a new sample from [0, K-1) but skip the current index.
            r = rng.integers(0, num_classes - 1, size=num_annos)
            alternate_idx = r + (r >= cur_idx)

            # Create a mask where we only change annotations that fall below the mean.
            shift_mask = rng.random(size=num_annos) < mean
            final_idx = np.where(shift_mask, alternate_idx, cur_idx)
            new_category_ids = sorted_classes[final_idx].tolist()

            ds_copy = copy.deepcopy(dataset)
            annos_copy = ds_copy.truth.annotations

            for ann, new_id in zip(annos_copy, new_category_ids, strict=True):
                ann.category_id = new_id

            ds_dict = tp.cast(NoisyDatasetWithMean, {"dataset": ds_copy, "class_jitter_mean": mean, "seed": seed})
            noisy_datasets.append(ds_dict)

    return noisy_datasets


# Tools to Evaluate a Classification Filter
def class_truth_dataframe(filter_output: FilterOutput, oracle_ds: Dataset, noisy_ds: Dataset) -> pd.DataFrame:
    """Get a dataframe of the truth for each false alarm acted on by some classification filter.

    Under class shift, some false alarm predictions are actually true positives.
    We can get the true identity of the FAs if we have access to the oracle (un-noised) dataset.

    Returns a dataframe with the following info:
        pred_id: The annotation id, which are the same ids as in the prediction Coco.
        oracle_truth_cat_id: The original category id of the truth dataset.
        noisy_truth_cat_id: The category id of the shifted truth dataset.
        pred_cat_id: The category id of the prediction dataset.
        drop_prob: The drop probability assigned by a classification filter (in the `filter_output`).
        pred_label: The true identity of the prediction. One of {real, pseudo}.
            real = Truth label has not been changed
            pseudo = Truth label has been changed
        confidence: The prediction confidence stored in the prediction Coco.
        auc: The overall performance of the classification filter.

    Args:
        filter_output: The filter output from running a classification filter on `noisy_ds`.
        oracle_ds: The original, not noisy dataset.
        noisy_ds: The oracle dataset after classification noise was applied.

    Returns:
        Dataframe with columns: fa_id, drop_prob, pred_label, confidence, auc
    """
    suggestion_txt = "Ensure `noisy_ds` is obtained by applying class noise to `oracle_ds`."
    if noisy_ds.preds.annotations != oracle_ds.preds.annotations:
        raise ValueError("`noisy_ds` and `oracle_ds` do not have matching prediction annotations. " + suggestion_txt)

    truth, drop_probs = class_truth_and_pred(filter_output, oracle_ds, noisy_ds)

    # get confidences of each prediction
    pred_ids = filter_output.pred_ids[~filter_output.pred_ignore_mask]  # Match length of truth and drop_probs
    confidences = [oracle_ds.preds.get_annotation(p_id).metadata["score"] for p_id in pred_ids]
    oracle_truth = [oracle_ds.truth.get_annotation(p_id).category_id for p_id in pred_ids]
    noisy_truth = [noisy_ds.truth.get_annotation(p_id).category_id for p_id in pred_ids]
    preds = [oracle_ds.preds.get_annotation(p_id).category_id for p_id in pred_ids]

    # get AUC score
    if len(set(truth)) == 1:
        msg = (
            "AUC is NAN because only one class is present the truth array. "
            "Ensure `oracle_ds.preds` has false alarms and `noisy_ds` is actually a "
            "class jittered version of `oracle_ds`."
        )
        warnings.warn(UserWarning(msg), stacklevel=2)
        auc = np.nan
    else:
        auc = roc_auc_score(truth, drop_probs)

    return pd.DataFrame(
        {
            "pred_id": pred_ids,
            "oracle_truth_cat_id": oracle_truth,
            "noisy_truth_cat_id": noisy_truth,
            "pred_cat_id": preds,
            "drop_prob": drop_probs,
            "pred_label": ["real" if label == 0 else "pseudo" for label in truth],
            "confidence": confidences,
            "auc": auc,
        }
    )


def class_truth_and_pred(
    filter_output: FilterOutput, oracle_ds: Dataset, noisy_ds: Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """Get the true and predicted identities.

    Use to compute a class shift filter's AUC score, plot ROC curve, precision vs recall curve, etc.

    Notes:
        'real' = Truth label has not been changed
        'pseudo' = Truth label has been changed

    Args:
        filter_output: The filter output from running a classification filter on `noisy_ds`.
        oracle_ds: The original, not noisy dataset.
        noisy_ds: The oracle dataset after class noise was applied.

    Returns:
        (NDArray of truth where 0=real 1=pseudo, NDArray of drop probabilities)
        where N = number of predictions
    """
    # get all prediction ids
    pred_ids = [annot.id for annot in oracle_ds.preds.annotations]

    pseudo_fa_ids = []
    for annot in noisy_ds.truth.annotations:
        oracle_gt_id = oracle_ds.truth.get_annotation(annot.id)

        # If the noisy truth label is shifted from the oracle truth label then it is psuedo
        if oracle_gt_id.category_id != annot.category_id:
            pseudo_fa_ids.append(annot.id)

    # truth labels (0 = real, 1 = pseudo)
    truth = np.zeros_like(pred_ids)
    truth[np.isin(pred_ids, pseudo_fa_ids)] = 1

    return truth, filter_output.truth_drop_prob
