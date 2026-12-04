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
import random
import time

import typing_extensions as tp

from colt.noising.noisers._base import Noiser

from ._base import NoiseApplier
from .by import By
from .dists import ApplierDistribution


class ProbabilisticNoiseApplier(NoiseApplier):
    """Probabilistically applies a Noiser over the dataset."""

    def __init__(
        self,
        noises: Noiser | tp.Sequence[Noiser],
        distribution: ApplierDistribution,
        *,
        by: tp.Literal["annotation", "image", "category"] | By = "annotation",
        per_entity: bool = True,
    ):
        """Instantiate the applier.

        Args:
            noises: A Noise or several Noise. Should be various intesnities of the same Noise.
            distribution: The probability distribution to sample from.
            by: Over what type of items in the dataset to apply the Noiser to.
                - 'annotation': Apply to a portion of the (ground truth) annotations.
                - 'image': Apply to a portion of the images.
                - 'category': Apply to a portion of the categories.
                Custom functions can be passed, too.
            per_entity: Whether to vary the intra-image, intra-category, etc. noise application. Does not change
                anything if `by` == "annotations".
        """
        super().__init__(
            noises=noises,
            by=by,
            per_entity=per_entity,
        )
        self.dist = distribution
        self.param: tuple[float | None]

    def __call__(self, ds):  # noqa: D102
        datasets = []
        for param in self.dist.parameterizations:
            self.param = param
            datasets.extend(super().__call__(ds))

        return datasets

    def set_samples(self, seeds: int | tp.Sequence[int] | None = None):
        """Set the seeds to use in sampling.

        Args:
            seeds: The seed(s) to use for the applier's random number generator.
        """
        if isinstance(seeds, int):
            seeds = [seeds]

        if seeds is None:
            seeds = [int(time.time())]

        self.samples = seeds

    def get_intensity(self):  # noqa: D102
        return 1.0

    def _sample(self, objs):
        objs = self.dist(objs, self.param)
        return objs

    def _set_sample(self, sample):
        random.seed(sample)
