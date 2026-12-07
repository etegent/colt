Run a sparsity filter on a dataset which has been noised with cluster sparsity.

This example shows you how to:

1. Test a filter on different sparsity scenarios, such as from low to high sparsity and on different random seeds.
2. Evaluate a filter with AUC score, which measure it's ability to drop false alarm predictions that actually should be dropped.
We call these false alarms, "pseudo false alarms" since they are actually true positives with missing ground truth.
3. Get a "Sparsity Intensity vs AUC score" plot for a sparsity filter.


<!-- name: test_sparsity_experiment; fixtures: synthetic_dataset_full_preds, synthetic_dataset_full_truth, synthetic_dataset_full_pred_embeddings -->
```python
import pandas as pd
import seaborn as sns

import colt.filters.similarity_filter as simf

from colt.data import Dataset
from colt.embedding.dataloaders import pil_chip_dataloader
from colt.embedding.feature_extractors import get_clip_embedder
from colt.analysis import make_sparse_datasets, sparsity_truth_dataframe

```

```py
# Load Dataset
oracle_ds = Dataset(truth="path/to/your/truth/coco.json", preds="path/to/your/prediction/coco.json", association_threshold=10)
```

<!-- name: test_sparsity_experiment
```python
# Apply cluster sparsity to Dataset
from colt._testing import synthetic_data

oracle_ds = Dataset(truth=synthetic_dataset_full_truth, preds=synthetic_dataset_full_preds, association_threshold=10)
def calculate_embeddings(ds):
    return synthetic_data.generate_pred_embeddings(ds)
```
-->

<!-- name: test_sparsity_experiment -->
```python
# Apply cluster sparsity to Dataset
noisy_datasets = make_sparse_datasets(oracle_ds)
```


Note you can use get_clip_embedder to calculate the embeddings while the filter runs like so

```py
embedder1 = get_clip_embedder()
clip_sim_filter = simf.BaselineSimilarityFilter(embedder1, pil_chip_dataloader)
```
Or you can calculate them beforehand and pass them in like so.

<!-- name: test_sparsity_experiment -->
```python

# Calculate embeddings and instantiate Similarity Filter
embeddings = calculate_embeddings(oracle_ds)
similarity_filter = simf.BaselineSimilarityFilter(None, None)

# Run the filter on each noisy dataset
dfs = []
for noisy_dict in noisy_datasets:
    # The output of a NoisePipeline is a dictionary, so we should extract the info we need from it
    # get last dataset in the list, this is after all noise steps have been applied
    noisy_ds = noisy_dict["dataset"][-1]

    filter_output = similarity_filter(noisy_ds, cached_embed=embeddings)

    # evaluate the filter's performance with the oracle and noised dataset
    df = sparsity_truth_dataframe(filter_output, oracle_ds, noisy_ds)

    # record some extra experimental info
    df["sparsity_intensity"] = noisy_dict["sparsity_mean"]
    df["sparsity_seed"] = noisy_dict["sample"][-1]
    dfs.append(df)

# We can look at the filter's output drop probabilities
sns.histplot(dfs[0].drop_prob)

# We can look at the correlation of prediction confidence and drop probability
sns.scatterplot(dfs[0], x="confidence", y="drop_prob")

# Usually we don't need the per-prediction information and only care about filter-level info

# So we can remove the per-prediction stuff
drop_columns = ['pred_id', 'drop_prob', 'pred_label', 'confidence']
small_dfs = [df.drop(drop_columns, axis=1).drop_duplicates() for df in dfs]

# And combine all the noise trials together
results = pd.concat(small_dfs).reset_index()

# Then you can plot performance across noise intensities
sns.lineplot(results, x="sparsity_intensity", y="auc")
```

<!-- name: test_sparsity_experiment
```python
assert len(dfs) == 15
```
-->
