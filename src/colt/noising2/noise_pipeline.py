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
# NoisePipeline, NoiseProtocol
import itertools
from collections.abc import Sequence

from colt.data import Dataset
from colt.noising.appliers._base import NoiseApplier, NoisyDatasetDict


class NoisePipeline:
    """Executes one or more `NoiseApplier` objects in sequence to a dataset."""

    appliers: list[NoiseApplier]

    def __init__(self, appliers: NoiseApplier | Sequence[NoiseApplier]):
        """Apply noise appliers to a Dataset.

        Args:
            appliers: One or more `NoiseAppliers` to apply noise to a dataset.
        """
        self.appliers = list(appliers) if isinstance(appliers, Sequence) else [appliers]

    def __call__(self, ds: Dataset) -> list[NoisyDatasetDict]:
        """Noise the dataset.

        Args:
            ds: The dataset to noise.

        Returns:
            A list of dictionaries where each entry represents a path from `ds` to a dataset that has had
                all `Noise`s, their intensities, and samples specified by the given `NoiseApplier`(s) applied to it.
        """
        output = {
            "noise": [None],
            "intensity": [0],
            "sample": [None],
            "dataset": [ds],
        }
        datasets = [self.appliers[0](output)]
        for applier in self.appliers[1:]:
            datasets = [applier(ds) for ds in itertools.chain.from_iterable(datasets)]
        datasets = list(itertools.chain.from_iterable(datasets))

        return datasets
