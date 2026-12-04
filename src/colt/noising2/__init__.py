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
"""Module for all classes and functions relating to synthetic noise insertion into data.

This functionality is primarily intended to ease development and testing of COLT, but is not intended for API users.
As such, it may change faster than the filtering and data APIs.

There are a FIVE key components:

- Noise Kernels (`colt.noising2.kernels`)
- Samplers (`colt.noising2.samplers`)
- ApplyToFunctions (`colt.noising2.apply_to`)
- A Noise Applier (`colt.noising2.applier`)
- A Noise Pipeline (`colt.noising.NoisePipeline`)

## Noise Kernels

Noise kernels are objects that implement _types_ of noise, such as sparsity or
localization jitter. Noise kernels receive a dataset and a list of annotations to
act upon. They return a list of annotation to remove and a new list to add to
that dataset.

IDEALLY, noise kernels are deterministic functions, but they aren't required to be.

## Samplers and ApplyToFunctions

Since noise kernels define how one or more annotations should be noised, a sampler and ApplyToFunction jointly
determine _which_ annotations should be passed to the noise kernel.

Samplers are functions that accept a list of objects and return a subset of them. For instance, a sampler could select
50% of objects, the first 5 objects, and so forth.

ApplyToFunctions decide over _what_ the samplers are invoked. So, using `FirstKSampler(5)` with
`apply_to="annotations_in_each_image"` will result in the noise kernel being applied to the first 5 annotations in
each image. By default, `apply_to="annotations"`, which will pass the entire set of annotations to the sampler in one
batch.

## The NoiseApplier

A noise applier coordinates run one or more noise kernels, samplers, apply_to_functions, and random seeds over a
dataset. To run a single kernel, sampler, apply_to_function, and random seed, use
`colt.noising2.applier.apply_noise_to_dataset`.

The NoiseApplier is flexible by design. As an example, consider this applier setup:

```python
from colt.noising2.applier import NoiseApplier
from colt.noising2.samplers import UniformSampler
from colt.noising2.kernels import DropOut

applier = NoiseApplier(
    kernels=[DropOut()],
    seeds=[314, 315, 316],
    sampler_bundles=[
        # SamplerBundles are Sampler/ApplyToFunction pairs.
        (UniformSampler(0.5), "images"),

        # If only a Sampler is provided, it will be applied to annotations.
        UniformSampler(0.5),
    ]
)
outputs = applier(<my_dataset>)
```

This applier will run a series of 6 noisings `(len(kernels) * len(seeds) * len(sampler_bundles))` where it first
will apply DropOut to the annotations in about 50% of images (using three different random seeds), then apply DropOut
to 50% of the annotations overall (using three different random seeds, again).

## The Noise Pipeline

A Noise Pipeline executes one or more `NoiseApplier` objects in sequence to a dataset, enabling sophisticated
and highly flexible experiments involving synthetically-induced noise. For two noise appliers $i$ and $j$, each of which
would separately produce $N_i$ and $N_j$ outputs per dataset input, the composite `NoisePipeline` will produce
$N_i * N_j$ output datasets, featuring $N_j$ noise applications to each of the $N_i$ output datasets from the first
applier.
"""

from .applier import NoiseApplier as NoiseApplier
from .applier import NoisyDatasetDict as NoisyDatasetDict
from .noise_pipeline import NoisePipeline as NoisePipeline
