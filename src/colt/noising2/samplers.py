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
"""Entity Samplers.

These can be paired with a NoiseKernel and ApplyToFunction to define a noise invocation.
"""

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass

import typing_extensions as tp

T = tp.TypeVar("T")


def _make_rng(rng: random.Random | None = None):
    if rng is not None:
        return rng
    return random.Random()


class EntitySampler(ABC):
    """Base class for entity samplers."""

    @abstractmethod
    def __call__(self, objs: tp.Sequence[T], *, rng: random.Random | None = None) -> tp.Sequence[T]:
        """Return a subsample of the `objs` using the given `rng` instance."""

    @abstractmethod
    def get_parameters(self) -> tp.Any:
        """Get the parameters of the current EntitySampler."""


@dataclass
class BetaSampler(EntitySampler):
    """Sample from a set of entities following a proportion sampled from a beta distribution.

    Notes:
        When the `BetaSampler` is called with a set of objects `objs`, a proportion `p` elements
        will be drawn from `objs` where `p ~ Beta(alpha, beta)`. `p` is drawn indepedently for each set of objects
        `objs_i`.

        This is a useful sampler for ApplyToFunctions which generate multiple sets of objects, such as the
        "annotations_in_each_image" function, since it allows for noise probability to vary image-to-image.

    See Also:
        The `from_mean_concentration` classmethod to use the phi-kappa formulation, which uses.

    Parameters:
        alpha: The alpha parameter (>0)
        beta: The beta parameter (>0).
    """

    alpha: float
    beta: float

    @classmethod
    def from_mean_concentration(cls, mean: float, concentration: float):
        """Produce a BetaSampler using the phi-kappa parameterization.

        Args:
            mean: Phi, or the mean of the distribution in (0, 1).
            concentration: Kappa, which measures the concentration of the distribution (>0).

                Larger values tend towards a normal-shaped distribution, whereas smaller values will be more
                U-shaped.

        """
        alpha = mean * concentration
        beta = (1 - mean) * concentration
        return cls(alpha, beta)

    @tp.override
    def __call__(self, objs: tp.Sequence[T], *, rng: random.Random | None) -> tp.Sequence[T]:
        rng = _make_rng(rng)
        val = rng.betavariate(self.alpha, self.beta)
        return [obj for obj in objs if rng.random() < val]

    @tp.override
    def get_parameters(self):
        return (self.alpha, self.beta)


@dataclass
class UniformSampler(EntitySampler):
    """The uniform distribution. Samples a random selection of entities based on a given probability."""

    p: float

    @tp.override
    def __call__(self, objs, *, rng):
        rng = _make_rng(rng)
        p = self.p
        return [obj for obj in objs if rng.random() <= p]

    @tp.override
    def get_parameters(self):
        return self.p


@dataclass
class FirstKSampler(EntitySampler):
    """Takes the first K elements from the sequence."""

    k: int

    @tp.override
    def __call__(self, objs, *, rng):
        return objs[: self.k]

    @tp.override
    def get_parameters(self):
        return self.k


@dataclass
class RandomKSampler(EntitySampler):
    """Uniformly samples K elements from the sequence.

    Parameters:
        k: If an integer, the number of elements to uniformly sample. If a float, then a proportion of elements to
            uniformly sample.

    See Also:
        UniformSampler: A Sampler which draws elements with probability `p`, resulting in draws which can have a
            variable number of elements. THis sampler will always draw _exactly_ the specified number of elements.
    """

    k: int | float

    @tp.override
    def __call__(self, objs: tp.Sequence[T], *, rng: random.Random | None = None) -> tp.Sequence[T]:
        rng = _make_rng(rng)

        if isinstance(self.k, int):
            return rng.choices(objs, k=self.k)

        return rng.choices(objs, k=int(self.k * len(objs)))

    @tp.override
    def get_parameters(self):
        return self.k


class AllSampler(EntitySampler):
    """Take all elements from the sequence."""

    @tp.override
    def __call__(self, objs, *, params, rng=None):
        return objs

    @tp.override
    def get_parameters(self):
        return None
