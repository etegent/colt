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
"""The public API for using COLT as an application.

## Programmatic Usage

The `filter` method is the main entrypoint. It accepts COCO files corresponding to ground truth and predictions, as well
as configuration for COLT's filters, and produces new truth and prediction files.

See also: `colt.cli` for the `colt filter` terminal command.

## Testing COLT with synthetic data

This module also exposes the `ColtTestbed` and `DatasetComparer` objects. The `ColtTestbed` automates running a set of
COLT filters against a series of synthetically-noised datasets, computing the impact on metrics like PDec@FAR or AP50.
`DatasetComparer` runs a `ColtTestbed` against many source datasets, ranking the
"""

import logging
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import typing_extensions as tp
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from colt.combiners import FilterCombiner
from colt.config import DataConfig, FilterConfig
from colt.data import Dataset
from colt.data.coco import Coco
from colt.noising import NoisePipeline, NoisyDatasetDict

logger = logging.getLogger(__name__)

__all__ = ("ColtTestbed", "DatasetComparer", "filter")

_DEFAULT_THRESH: tp.Final[float] = 0.5


class ColtTestbed:
    """A testbed for evaluating COLT filters on noisy datasets."""

    def __init__(
        self,
        noise_pipeline: NoisePipeline,
        filter_combiner: FilterCombiner,
        evaluator_fn: tp.Callable[[Dataset], float],
    ):
        """Initialize the testbed.

        Args:
            noise_pipeline: The noise pipeline to noise the dataset.
            filter_combiner: The filter combiner to filter the noised data.
            evaluator_fn: A function to get metrics before and after noising/filtering.
        """
        self.noise_pipeline = noise_pipeline
        self.filter_combiner = filter_combiner
        self.evaluator = evaluator_fn
        self.results: list[NoisyDatasetDict] = []

    def plot(self) -> tuple[Figure, Axes]:
        """Produce the generalization gap plot.

        Returns:
            The produced `Figure` and `Axes` objects.
        """
        if not self.results:
            msg = "Must call `run()` before plotting!"
            raise RuntimeError(msg)

        fig, ax = plt.subplots()

        intensities = set()
        clean_metrics = defaultdict(list)
        ares_metrics = defaultdict(list)
        colt_metrics = defaultdict(list)

        # Want everything to start at 0 even if the Noise doesn't actually do this
        intensities.add(0)
        clean_metric = self.results[0]["metrics"]["clean"]
        clean_metrics[0].append(clean_metric)
        ares_metrics[0].append(clean_metric)
        colt_metrics[0].append(clean_metric)

        for d in self.results:
            intensity = d["intensity"][-1]
            intensities.add(intensity)

            clean_metrics[intensity].append(d["metrics"]["clean"])
            ares_metrics[intensity].append(d["metrics"]["baseline"])
            colt_metrics[intensity].append(d["metrics"]["filtered"])

        ares_low, ares_med, ares_high = [], [], []
        colt_low, colt_med, colt_high = [], [], []
        intensities = np.sort(np.array(list(intensities)))
        for intensity in intensities:
            clean = np.array(clean_metrics[intensity])
            ares = np.array(ares_metrics[intensity])
            colt = np.array(colt_metrics[intensity])

            ares_pct_diff = np.abs(((ares - clean) / clean) * 100)
            ares_low.append(np.quantile(ares_pct_diff, q=0.25))
            ares_med.append(np.median(ares_pct_diff, axis=0))
            ares_high.append(np.quantile(ares_pct_diff, q=0.75))

            colt_pct_diff = np.abs(((colt - clean) / clean) * 100)
            colt_low.append(np.quantile(colt_pct_diff, q=0.25))
            colt_med.append(np.median(colt_pct_diff, axis=0))
            colt_high.append(np.quantile(colt_pct_diff, q=0.75))

        p = ax.plot(intensities, ares_med, label="ARES Only")
        c = p[0].get_color()
        ax.fill_between(intensities, ares_low, ares_high, color=c, alpha=0.1)

        p = ax.plot(intensities, colt_med, label="ARES + COLT")
        c = p[0].get_color()
        ax.fill_between(intensities, colt_low, colt_high, color=c, alpha=0.1)

        ax.set_xlabel("Label Noise Intensity")
        ax.set_ylabel("Test Metric Error (% Difference)")
        ax.legend()
        ax.set_xticks([0, max(intensities)])
        ax.set_xticklabels(["No Noise", "Maximum Noise"])

        return fig, ax

    def run(self, ds: Dataset, threshold: float = _DEFAULT_THRESH) -> list[dict]:
        """Run the entire COLT pipeline.

        Args:
            ds: The dataset for this experiment.
            threshold: Threshold for dropping.

        Returns:
            A list of dictionaries containing each noise "pathway"'s information, the intermediate datasets,
                the filter outputs, and the clean/baseline/filtered metrics.
        """
        self._noise(ds)
        self._filter(threshold)
        self._evaluate(ds)
        self._sort_noise()

        return self.results

    def _noise(self, ds: Dataset):
        self.results = self.noise_pipeline(ds)

    def _filter(self, threshold: float = _DEFAULT_THRESH):
        """Filter all the noisy datasets."""
        for result in self.results:
            this_ds: Dataset = result["dataset"][-1]

            combined_filter_output, *rest_outputs = self.filter_combiner(this_ds)
            filtered_ds = self.filter_combiner.drop_annotations(this_ds, combined_filter_output, threshold)
            result["filtered_dataset"] = filtered_ds
            result["filter_outputs"] = {o.metadata["source_name"]: o for o in rest_outputs}
            result["combined_filter_output"] = combined_filter_output

    def _evaluate(self, ds: Dataset):
        clean_metric = self.evaluator(ds)

        for result in self.results:
            this_ds: Dataset = result["dataset"][-1]
            baseline_metric = self.evaluator(this_ds)
            filtered_metric = self.evaluator(result["filtered_dataset"])
            result["metrics"] = {
                "clean": clean_metric,
                "baseline": baseline_metric,
                "filtered": filtered_metric,
            }
            baseline_pct_diff = np.abs(((baseline_metric - clean_metric) / clean_metric) * 100)
            filtered_pct_diff = np.abs(((filtered_metric - clean_metric) / clean_metric) * 100)

            result["baseline_error"] = baseline_pct_diff
            result["filtered_error"] = filtered_pct_diff

    def _sort_noise(self):
        """Sort results based on the error observed in the baseline metric computation as a proxy for intensity."""
        self.results.sort(key=lambda x: x["baseline_error"])

    def results_to_df(self):
        """Get a pandas DataFrame of the results of this testbed."""
        import pandas as pd

        # Remove all the datasets.
        for result in self.results:
            del result["dataset"]
            del result["filtered_dataset"]
        return pd.DataFrame(self.results)

    @classmethod
    def from_config(cls):
        """Construct a Testbed from a configuration object."""
        raise NotImplementedError("config-based instantiation has not been implemented.")


class DatasetComparer:
    """Runs a `ColtTestbed` on various datasets and ranks their performance."""

    def __init__(self, testbed: ColtTestbed):
        """Initialize the comparer.

        Args:
            testbed: The testbed.
        """
        self.testbed = testbed
        self.results = []

    def run(self, datasets: tp.Iterable[Dataset], threshold: float = _DEFAULT_THRESH):
        """Run the comparer.

        Args:
            datasets: The datasets to compare.
            threshold: The threshold above which labels are dropped.

        Returns:
            Nothing.
        """
        for dataset in datasets:
            self.results.append(self.testbed.run(dataset, threshold))

    def rank(self, ax: Axes | None = None):
        """Produce a ranking for the datasets."""
        if not self.results:
            msg = "No results have been computed. Call `run(...)` first."
            raise RuntimeError(msg)

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        for i, testbed_results in enumerate(self.results):
            # Produce a list of metrics sorted by the baseline intensity
            baseline = np.array(
                [testbed_results[0]["metrics"]["clean"]] + [r["metrics"]["baseline"] for r in testbed_results]
            )
            filtered = np.array(
                [testbed_results[0]["metrics"]["clean"]] + [r["metrics"]["filtered"] for r in testbed_results]
            )
            x = np.linspace(0, 1, len(baseline))
            ax.plot(x, baseline, c="orange", label="Noisy Evaluation")
            ax.plot(x, filtered, c="green", label="Filtered Evaluation")
            if i == 0:
                ax.legend()
                ax.set_xticks([0, 1], ["Least Noise", "Most Noise"])
                ax.set_xlim(left=-0.25, right=1.25)
            ax.text(x[0] - 0.225, baseline[0], f"Dataset {i + 1}")
            ax.text(x[0] - 0.225, filtered[0], f"Dataset {i + 1}")
            ax.text(x[-1] + 0.01, baseline[-1], f"Dataset {i + 1}")
            ax.text(x[-1] + 0.01, filtered[-1], f"Dataset {i + 1}")

        return fig, ax


def filter(
    ground_truth_gc: Coco | str | Path,
    prediction_gc: Coco | str | Path,
    data_config: DataConfig,
    filter_config: FilterConfig,
    drop_threshold: float = 0.5,
    dry_run: bool = False,
) -> tuple[Coco, Coco]:
    """Filter ground truth and predictions by removing annotations that are likely to be noisy.

    Args:
        ground_truth_gc: The ground truth annotations. Can be a `Coco` object or a path to one.
        prediction_gc: The prediction annotations. Can be a ` Coco` object or a path to one.
        data_config: A config that specifies how to setup the :class:`colt.data.dataset`.
        filter_config: A config that specifies how to setup all :class:`colt.filters.FilterOutput`.
        drop_threshold: The threshold for noise at or above which annotations will be dropped.
        dry_run: Do not filter out the annotations but still compute all drop probabilities. NOT CURRENTLY IMPLEMENTED.

    Returns:
        Filtered truth/predictions with information about the filtering (probabalities, filter specifications, etc.).
    """
    dataset = data_config.to_dataset(ground_truth_gc, prediction_gc)
    filter_combiner = filter_config.to_filter_combiner()
    combined, *_rest = filter_combiner(dataset)

    if dry_run:
        msg = "`dry_run` is not yet supported."
        raise NotImplementedError(msg)

    filtered_ds = filter_combiner.drop_annotations(dataset, combined, drop_threshold, False)
    return filtered_ds.truth, filtered_ds.preds
