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
from collections.abc import Sequence

import typing_extensions as tp

from colt.noising.noisers._base import Noiser

from ._base import NoiseApplier

T = tp.TypeVar("T")


class UniformNoiseApplier(NoiseApplier):
    """Uniformly applies a Noiser over the dataset."""

    def __init__(
        self,
        noises: Noiser | tp.Sequence[Noiser],
        *,
        application_rate: float | Sequence[float] | None = 0.5,
        application_num: int | Sequence[int] | None = None,
        by: tp.Literal["annotation", "image", "category"] = "annotation",
        per_entity: bool = False,
    ):
        """Instantiate the applier.

        Args:
            noises: A Noise or several Noise. Should be various intesnities of the same Noise.
            application_rate: The proportion of samples to noise. Mutually exclusive with `drop_num`. Can be
                a single value or a sequence of them.
            application_num: The number of samples to noise. Mutually exclusive with `drop_rate`. Can be
                a single value or a sequence of them.
            by: Over what type of items in the dataset to apply the Noiser to.
                - 'annotation': Apply to a portion of the (ground truth) annotations.
                - 'image': Apply to a portion of the images.
                - 'category': Apply to a portion of the categories.
            per_entity: Whether to vary the intra-image, intra-category, etc. noise application.

        Note:
            When `by` == "annotation" `per_thing` will do nothing.
        """
        super().__init__(noises=noises, by=by, per_entity=per_entity)

        if (application_rate is not None) and (application_num is not None):
            msg = "Only one of `application_rate` or `application_num` can be supplied."
            raise ValueError(msg)

        if (application_rate is None) and (application_num is None):
            msg = "One of `application_rate` or `application_num` must be supplied."
            raise ValueError(msg)

        if (application_rate is not None) and (not isinstance(application_rate, Sequence)):
            application_rate = [float(application_rate)]

        if (application_num is not None) and (not isinstance(application_num, Sequence)):
            application_num = [int(application_num)]

        self.probs = application_rate
        self.nums = application_num
        self.prob = None
        self.nums = None

    def _set_sample(self, sample):
        self.rng = random.Random(sample)

    @tp.override
    def __call__(self, ds):
        if self.probs is not None:
            return self._call_probs(ds)

        return self._call_nums(ds)

    def _call_probs(self, ds):
        datasets = []
        for prob in self.probs:  # pyright: ignore[reportOptionalIterable]
            self.prob = prob
            datasets.extend(super().__call__(ds))

        return datasets

    def _call_nums(self, ds):
        datasets = []
        for num in self.nums:  # pyright: ignore[reportOptionalIterable]
            self.num = num
            datasets.extend(super().__call__(ds))

        return datasets

    def _sample(self, objs):
        if self.prob is not None:
            return self.rng.sample(objs, round(len(objs) * self.prob))  # pyright: ignore[reportArgumentType]

        return self.rng.sample(objs, self.num)  # pyright: ignore[reportArgumentType]

    def set_samples(self, seeds: int | Sequence[int] | None = None):
        """Set the seeds to use in sampling.

        Args:
            seeds: The seed(s) to use for the applier's random number generator.
        """
        if isinstance(seeds, int):
            seeds = [seeds]

        if seeds is None:
            seeds = [int(time.time())]

        self.samples = seeds

    @tp.override
    def get_intensity(self):
        return float(self.prob or self.num)
