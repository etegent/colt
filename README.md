# COLT (COrrective Lens for Testing)

COLT is a framework and tools for evaluating AI/ML object detection algorithms on data that may be noisy. Noise can include
missing truth annotations, wrong or incompatible class labels, and/or poorly localized annotations. To do this, COLT provides implementations
of "filters" that determine which predictions or truth labels should be "dropped" during downstream metric calculation. Additional filters can
be implemented by users for more exotic scenarios.

## Examples

### Running a Noising and Filtering Experiment
```python
from colt.data import Dataset
dataset = Dataset("<path to truth>", "<path to preds>", association_threshold=10)

# After creating a dataset, we can start setting up the noising experiment. We will construct
# one or more "Noisers" with varying severities.
from colt.noising import NoisePipeline
from colt.noising.noisers import AllNoiser, BoxJitterer
from colt.noising.appliers import UniformNoiseApplier

# Construct a noiser with an applier that together drop all annotations from 20% of images
all_applier = UniformNoiseApplier([AllNoiser()], application_rate=0.2, by="image")
# Set the "samples" for the applier. Since this is the `UniformNoiseApplier`, this sets the random number
# generator to use each of the given seeds when providing the images to remove annotations from.
all_applier.set_samples([1, 2, 3])

# These noisers shift bounding boxes in the x and y direction by a number between 0 and the provided bounds.
# In this case, the first one is from -10 to 10 pixels, -25 to 25, and so on.
jitterers = [
    BoxJitterer(do_shift=True, shift_amount=shift, direction="xy", seed=314)
    for shift in [
        (-10, 10),
        (-25, 25),
        (-100, 100),
        (-250, 250),
    ]
]
# Again apply this noise type uniformly across images (this time 50%).
jitter_applier = UniformNoiseApplier(jitterers, application_rate=0.5, by="image")
jitter_applier.set_samples([1, 2, 3])

# A `NoisePipeline` will handle making the noisy datasets.
# Each version of the noise types denoted by (sample, intensity) (handled by the appliers)
# will be called on the dataset.
# Since we have multiple types of noise, they are run sequentially.
noise_pipeline = NoisePipeline([all_applier, jitter_applier])

noisy_dataset_dicts = noise_pipeline(dataset)
example_noisy_dataset = noisy_dataset_dicts[-1]["dataset"][-1]

# This is enough for producing noisy datasets. To round out testing,
#  we also furnish filters that should be evaluated and a metric evaluation method.
from colt.filters import DonutFilter, GroupedFAFilter
from colt.combiners import FilterCombiner, max_probs

# The `FilterCombiner` will run the given filters. `max_probs` will be called to combine the probability
# of dropping for each annotation by taking the maximum for each annotation provided by the filters.
filter_combiner = FilterCombiner([DonutFilter(80), GroupedFAFilter()], max_probs)
filter_results = filter_combiner(example_noisy_dataset)
new_dataset = filter_combiner.drop_annotations(example_noisy_dataset, filter_results[0], drop_threshold=0.5)
```

### Additional Examples

Additional Examples can be found on our [docs site](https://etegent.github.io/colt/info/)

## Contributing

This repository uses [`pre-commit`](https://pre-commit.com/). Make sure that the pre-commit hooks are installed by running `pre-commit install`.

## MIT License

MIT License

Copyright (c) 2026 ETEGENT TECHNOLOGIES, LTD.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject
to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
