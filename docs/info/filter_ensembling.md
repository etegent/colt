# Ensemble filters with "side-by-side" method.

"Side-by-side" = use the FilterCombiner to assign a prediction it's max drop probability among several filters.
The Filter combiner can also use a probabilistic sum or a rank max approach when combining filter outputs
Below is a basic example of using a confidence filter alongside the Similarity Filter

<!-- name: test_filter_ensemble; fixtures: synthetic_dataset_full_preds, synthetic_dataset_full_truth, synthetic_dataset_full_pred_embeddings -->
```python
from colt.data import Dataset
import colt.filters.similarity_filter as simf
from colt.embedding.dataloaders import pil_chip_dataloader
from colt.embedding.feature_extractors import get_clip_embedder
from colt.analysis import make_sparse_datasets, sparsity_truth_dataframe
from colt.combiners import FilterCombiner, max_probs, min_probs, probabilistic_sum, rank_avg, softmax_pooling
from colt.filters.confidence_filter import ConfidenceFilter, min_max_norm
from colt.filters.similarity_filter import BaselineSimilarityFilter
from colt.filters import DonutFilter, CategoryFilter

```

```py
# Load Dataset
oracle_ds = Dataset(truth="path/to/your/truth/coco.json", preds="path/to/your/prediction/coco.json", association_threshold=10)
```

<!-- name: test_filter_ensemble
```python
# Apply cluster sparsity to Dataset
from colt._testing import synthetic_data

oracle_ds = Dataset(truth=synthetic_dataset_full_truth, preds=synthetic_dataset_full_preds, association_threshold=10)
noisy_datasets = make_sparse_datasets(oracle_ds)
def calculate_embeddings(ds):
    return synthetic_data.generate_pred_embeddings(ds)
```
-->

# Ensemble the two filters with "side-by-side" method (FilterCombiner with max_probs)
Note you can use get_clip_embedder to calculate the embeddings while the filter runs

```py
embedder1 = get_clip_embedder()
clip_sim_filter = simf.BaselineSimilarityFilter(embedder1, pil_chip_dataloader)
conf_filter = ConfidenceFilter(normalize=min_max_norm)
filter_combiner = FilterCombiner([clip_sim_filter, ], max_probs)

```
or you can calculate them ahead of time and pass them to the filter combiner like so

<!-- name: test_filter_ensemble -->
```python
embeddings = calculate_embeddings(oracle_ds)

conf_filter = ConfidenceFilter(normalize=min_max_norm)
simf_filter = BaselineSimilarityFilter(None, None)
filter_array = [(simf_filter, {"cached_embed": embeddings}),
                conf_filter]
filter_ensemble = FilterCombiner(filters=filter_array, combiner_fn=max_probs)
ensemble_outputs = filter_ensemble(oracle_ds)
```

<!-- name: test_filter_ensemble
```python
# ensure the 2nd individual filter output is the same as if didn't use the FilterCombiner
direct_output = conf_filter(oracle_ds)
assert ensemble_outputs[2].truth_ignore_mask.all()
assert (ensemble_outputs[2].pred_drop_prob == direct_output.pred_drop_prob).all()
assert (ensemble_outputs[2].pred_ignore_mask == direct_output.pred_ignore_mask).all()

# check ensembled/combined output
assert ensemble_outputs[0].truth_drop_prob.sum() == 0  # these filters only act on predictions

```
-->


## Filter Combiner Output

Calling a `FilterCombiner` outputs a list of `FilterOutput`, equal in length to the number of filters used to instantiate the `FilterCombiner`.

The first `FilterOutput` is the combined output from all the filters. Each `FilterOutput` after is the individual output of each `Filter` in the same order defined in `FilterCombiner.filters`.
To note, the order of filters does not matter for the combining functions.

Below are the combiner functions:

1. `Max`: only the max of all filter drop probabilities is used
2. `Min`: the minimum probability among all filter outputs is used
3. `Probabilistic Sum`: Computes the probabilistic sum over all filter outputs.
    Eg. Drop prob 1 - (1 - filter1Output) * (1 - filter2Output) * ... (1 - filterNOutput)
4. `Softmax Pooling`: Vector Dot product of the softmax of the filter output array and the filter outputs themselves
5. `Rank Average`: Ensemble based on average rank of filter output. Note this is opnly useful with a larger number of filters

<!-- name: test_filter_ensemble -->
```python
donut_filter = DonutFilter(80)
category_filter = CategoryFilter(10)
conf_filter = ConfidenceFilter(normalize=min_max_norm)
donut_output = donut_filter(oracle_ds)
confidence_output = conf_filter(oracle_ds)
category_filter_output = category_filter(oracle_ds)

filter_combiner = FilterCombiner(filters=[category_filter,
                conf_filter, donut_filter], combiner_fn=max_probs)

filter_outputs = filter_combiner(oracle_ds)
filter_outputs[0] # This FilterOutput contains the max drop probabilities among the three filters
assert (filter_outputs[1].pred_drop_prob == category_filter_output.pred_drop_prob).all()
assert (filter_outputs[2].pred_drop_prob == confidence_output.pred_drop_prob).all()
assert (filter_outputs[3].pred_drop_prob == donut_output.pred_drop_prob).all()
```
