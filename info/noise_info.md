# Noise Info

## The Noising Module

To start, we can vary noise by type, intensity, and random seed.

1. Noisers: These implement the type of noise, such as sparsity or localilzation noise.
2. Appliers: These apply one or more Noisers in sequence to a COLT Dataset.
    - Users should use the Applier's `set_sample` method to define the Applier's samples. "Samples" is defined by each `NoiseApplier`, e.g. the `ProbabilisticNoiseApplier`'s samples are random seeds.
3. Noise Pipeline: This applies one or more Appliers in sequence to a COLT Dataset.

With these 3 objects, you can define a noise experiment with varying noise types, methods of noise application, and samples such as random seed.


## Noise Pipeline Output - Noising History

The output from a `colt.noising.NoisePipeline` is a dictionary of parallel lists, where each item in the list corresponds to the output of one step of the noise pipeline.

To note, the first item in every parallel list corresponds to the original dataset, without noise applied. After after that noise pipeline steps are applied sequentially and additively. So you can think of the output like the following:

1. Original/oracle dataset
2. Dataset after noise step 1
3. Dataset after noise step 1 and step 2
4. ...


#### An example noise pipeline for cluster sparsity:
<!-- name: test_noise_info; fixtures: synthetic_dataset_full -->
```python
from colt.association import agglomerative_clustering
from colt.noising import NoisePipeline
from colt.noising.appliers import NoisyDatasetDict, ProbabilisticNoiseApplier, by_cluster
from colt.noising.appliers.dists import BetaDistribution
from colt.noising.noisers import AllNoiser
from colt.analysis import beta_from_mean


means = [0.01, 0.05, 0.1, 0.25, 0.5]
seeds = [1, 2, 3]
alphas, betas = [], []
for mean in means:
    a, b = beta_from_mean(mean, 100)
    alphas.append(a)
    betas.append(b)

applier = ProbabilisticNoiseApplier(
        [AllNoiser()],
        BetaDistribution(alphas, betas),
        per_entity=False,
        by=by_cluster(agglomerative_clustering(1500)),
    )
applier.set_samples(seeds)
pipeline = NoisePipeline(applier)
noised_datasets = pipeline(synthetic_dataset_full)
assert len(noised_datasets) == 15
```

#### An example output from the noise pipeline:
```py
{
    "noise": [None, AllNoiser],
    "intensity": [0, 1.0],
    "sample": [None, 1],
    "dataset": [<original dataset>, <noised dataset>]
}
```

- "noise": The type of noise applied in the current step.
- "intensity": The intensity returned by `ProbabilisticNoiseApplier.get_intensity()`.
- "sample": Provided to `NoiseApplier.set_samples(...)` e.g. random seed
- "dataset": The original dataset, followed by the dataset after each noise step.
