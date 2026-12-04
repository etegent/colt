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
"""Functions and objects to apply noise to a dataset.

`apply_noise_to_dataset`
"""

import itertools
import random
from functools import partial

import typing_extensions as tp

from colt.data import Dataset
from colt.noising2.apply_to import ApplyToAlias, ApplyToFunction, get_apply_to
from colt.noising2.kernels import NoiseKernel
from colt.noising2.samplers import EntitySampler
from colt.types import OneOrMore

T = tp.TypeVar("T")
TSample = tp.TypeVar("TSample")

__all__ = ("NoisyDatasetDict", "NoiseApplier", "apply_noise_to_dataset")


SamplerBundle: tp.TypeAlias = tuple[EntitySampler, ApplyToAlias | ApplyToFunction] | EntitySampler


class NoisyDatasetDict(tp.TypedDict):
    """Output of the NoiseApplier.

    The NoisyDatasetDict is styled like a Struct of Arrays, where the i-th element of each attribute
    encodes the i-th noisy dataset produced or parameter used to produce the i-th dataset.
    """

    noise: list[NoiseKernel | None]
    intensity: list[float]
    seed: list[int | None]
    dataset: list[Dataset]
    sampler: list[SamplerBundle | None]


class NoiseApplier:
    """Applies one or more `NoiseKernel`s to a dataset across noise intensities and dataset subsets.

    A noised dataset is returned for each combination of:
    * Noise Kernel
    * RNG Seed
    * SamplerBundle.
    """

    def __init__(
        self,
        kernels: OneOrMore[NoiseKernel],
        seeds: OneOrMore[int] | None,
        sampler_bundles: SamplerBundle | list[SamplerBundle],
    ):
        """Initialize the noise applier to sample from given objects.

        Args:
            kernels: One or more NoiseKernels to execute. It is suggest that if multiple are provided, that they
                be escalating severities of the same fundamental noise type (e.g., increasing severities of BoxJitter).
            seeds: One or more random seeds to use for experiments, or None to leave un-seeded.
            sampler_bundles: One or more "SamplerBundles" used to select the annotations to noise.
                Each bundle has the form (Sampler, ApplyToFunction) or `Sampler`.
                If only a Sampler is provided, it is applied to all annotations in a single invocation.

                For acceptable values for the ApplyToFunction, see `colt.noising2.apply_to.get_apply_to`
        """
        self.kernels = list(kernels) if isinstance(kernels, tp.Sequence) else [kernels]
        self.seeds = list(seeds) if isinstance(seeds, tp.Sequence) else [seeds]

        # Validating bundles is trickier. It could be any of these forms:
        # - EntitySampler
        # - (Sampler, str)
        if not sampler_bundles:
            msg = f"At least one sampler bundle must be provided. Got {sampler_bundles}"
            raise ValueError(msg)

        self.bundles: list[SamplerBundle]

        match sampler_bundles:
            case list():
                self.bundles = sampler_bundles
            case EntitySampler() | tuple():
                self.bundles = [sampler_bundles]
            case _:
                msg = f"Unknown format of sampler_bundles: {sampler_bundles}."
                raise ValueError(msg)

    def __call__(self, ds: NoisyDatasetDict | Dataset) -> list[NoisyDatasetDict]:
        """Apply all NoiseKernels across all samples to the dataset.

        Args:
            ds: A Dataset to apply the Noise to, or an existing NoisyDatasetDict to extend.

        Returns:
            A list of NoisyDatasetDicts, with one per unique (random seed, noise kernel, sampler bundle) tuple.

            If a NoisyDatasetDict was provided as input, each output will _extend_ from the input dictionary. Otherwise,
            a new "base" noisy dataset dict will be created and used.
        """
        # `datasets` has one entry per sample / NoiseKernel pair.
        #  Each entry is the input dataset dict with artifacts from the noise to be applied stapled on.
        if isinstance(ds, Dataset):
            ds = NoisyDatasetDict(noise=[None], intensity=[0], seed=[None], dataset=[ds], sampler=[None])

        input_dataset = ds["dataset"][-1]
        datasets: list[NoisyDatasetDict] = []

        annotation_selector: ApplyToFunction | ApplyToAlias
        default_apply_to = "annotations"

        for seed, kernel, bundle in itertools.product(self.seeds, self.kernels, self.bundles):
            match bundle:
                case (EntitySampler() as s, apply_to):
                    sampler = s
                    annotation_selector = get_apply_to(apply_to)
                case EntitySampler() as s:
                    sampler = s
                    annotation_selector = default_apply_to
                case _:
                    msg = f"Unsupported bundle format: {bundle}"
                    raise ValueError(msg)

            # EXECUTE
            noisy_ds = apply_noise_to_dataset(
                input_dataset, kernel, sampler=sampler, apply_to=annotation_selector, seed=seed
            )
            ds_record = NoisyDatasetDict(
                {
                    "noise": [*ds["noise"], kernel],
                    "intensity": [*ds["intensity"], ds["intensity"][-1] + kernel.get_intensity()],
                    "seed": [*ds["seed"], seed],
                    "dataset": [*ds["dataset"], noisy_ds],
                    "sampler": [*ds["sampler"], (sampler, annotation_selector)],
                }
            )
            datasets.append(ds_record)

        return datasets


def apply_noise_to_dataset(
    ds: Dataset,
    noise_kernel: NoiseKernel,
    sampler: EntitySampler,
    apply_to: ApplyToAlias | ApplyToFunction = "annotations",
    seed: int | None = None,
) -> Dataset:
    """Noisify a dataset."""
    rng = random.Random(seed)
    annotation_selector = get_apply_to(apply_to)
    noisy_ds = noise_kernel(
        ds,
        annotation_selector(ds, partial(sampler.__call__, rng=rng)),
        rng=rng,
    )
    return noisy_ds
