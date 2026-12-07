# Sparsity Filters

Since we add sparsity to clean datasets,
we know what predictions are actually true positives and which are actually false alarms.

We can use these truth labels to evaluate sparsity filters like binary classifiers,
where a filter needs to identify the true postiives in the set of reported false alarms.
So, we can measure a filter's performance using an AuROC score,
which measures the ability of a binary classifier to distinguish the positive class (TPs) from the negative class (FAs).

As a reminder, sparsity filters act on the reported false alarms,
which may contain some small proportion of true positives due to sparse truth labels.

## Getting truth labels

There are several methods of getting truth labels.
In general, to get the "pseudo" FAs (TPs) you need:
1. The observed FAs = The reported false alarms after sparsity is applied to truth labels.
2. The oracle FAs = The actual false alarms when associated with the clean truth labels.

`pseudo FAs = observed FAs - oracle FAs`

But you could also use one of the following, depending on what's available:
- `pseudo FAs = oracle TPs - observed TPs`
- `pseudo FAs = observed FAs - oracle TPs`

### See the following diagrams to compute the pseudo FA set.
```
Observed FAs
+---------------+
|  Pseudo FAs   |
|               |
|  +----------+ |
|  |Oracle FAs| |
|  |          | |
|  +----------+ |
+---------------+

Oracle TPs
+---------------+
|  Pseudo FAs   |
|               |
|  +----------+ |
|  |Observed  | |
|  |TPs       | |
|  +----------+ |
+---------------+

Observed FAs
+-----------+
|           | Oracle TPs
|     +-----|-------+
|     |  x  |       |
+-----|-----+       |
      |             |
      +-------------+
x=Pseudo FAs
```

### See the following code to compute the pseudo FA set.

<!-- name: test_evaluating_filters; fixtures: synthetic_dataset_full -->
```python
from colt.analysis import make_sparse_datasets

noisy_datasets = make_sparse_datasets(synthetic_dataset_full, means=[0.1], seeds=[1])
noisy_ds = noisy_datasets[0]["dataset"][-1]
noisy_ds.associate()
synthetic_dataset_full.associate()
observed_fas = set(noisy_ds.get_FAs())
observed_tps = set(noisy_ds.get_TPs())
oracle_fas = set(synthetic_dataset_full.get_FAs())
oracle_tps = set(synthetic_dataset_full.get_TPs())

assert observed_fas - oracle_fas == oracle_tps - observed_tps == observed_fas.intersection(oracle_tps)
```
