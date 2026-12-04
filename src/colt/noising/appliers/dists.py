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
"""Probability distribution abstractions for the ProbabilisticNoiseApplier."""

import random

import typing_extensions as tp

T = tp.TypeVar("T")


class ApplierDistribution:
    """Base class for `ProbabilisticNoiseApplier` probability distributions."""

    parameterizations: list[tuple[float | int | None]]

    def __call__(self, objs: list[T], params: tuple[float | None]) -> list[T]:
        """Sample the distribution and get objects based on the sampled value.

        Args:
            objs: The entities to sample from.
            params: The parameters to pass to the distribution for sampling.

        Returns:
            List of sampled entities.
        """
        raise NotImplementedError


class BetaDistribution(ApplierDistribution):
    """The beta distribution. Bounded on [0, 1]."""

    def __init__(self, alphas: float | tp.Sequence[float], betas: float | tp.Sequence[float]):
        """Initialize the beta distribution.

        Args:
            alphas: Value or sequence of values for beta distribution's alpha parameter.
            betas: Value or sequence of values for beta distribution's beta parameter.

        Note:
            This distribution, when called, samples from a beta for each of the provided entities. If the sampled
                value is >= 0.5, the entity is included, otherwise it is excluded.
        """
        if isinstance(alphas, (float, int)):
            alphas = [alphas]

        if isinstance(betas, (float, int)):
            betas = [betas]

        if len(alphas) != len(betas):
            msg = "`alphas` and `betas` must be the same length!"
            raise ValueError(msg)

        self.parameterizations = [(a, b) for a, b in zip(alphas, betas, strict=False)]

    def __call__(self, objs, params):  # noqa: D102
        alpha, beta = params
        if alpha is None:
            return []

        val = random.betavariate(alpha, beta)
        return [obj for obj in objs if random.uniform(0, 1.0) <= val]


class UniformDistribution(ApplierDistribution):
    """The uniform distribution. Samples a random selection of entities based on given probability(ies)."""

    def __init__(self, probabilities: float | tp.Sequence[float]):
        """Initialize the alpha distribution.

        Args:
            probabilities: Value or sequence of values for probability.

        Note:
            This distribution, when called, samples from a uniform for each of the provided entities. If the sampled
                value is >= 0.5, the entity is included, otherwise it is excluded.
        """
        if isinstance(probabilities, float):
            probabilities = [probabilities]

        self.parameterizations = [(p,) for p in probabilities]

    def __call__(self, objs, params):  # noqa: D102
        (p,) = params
        if p is None:
            return []

        return [obj for obj in objs if random.uniform(0, 1.0) <= p]
