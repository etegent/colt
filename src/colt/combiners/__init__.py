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
"""The module for objects and methods to aggregate the outputs of multiple `Filter` objects.

The `FilterCombiner` is the object for running one or more filters and aggregating their results using
a `CombinerFunction`.

Example usage:

```python
from colt.combiners import max_probs
from colt.filters import BaselineSimilarityFilter, ConfidenceFilter
from colt.data import Dataset

my_dataset = Dataset(...)

combiner = FilterCombiner([], max_probs)
combiner.add_filter(BaselineSimilarityFilter(), kwargs={"embeddings": ...})
combiner.add_filter(ConfidenceFilter())

combined_outputs, sim_filt_outputs, conf_filt_outputs = combiner(my_dataset)
```
"""

from .combiner_functions import CombinerFunction as CombinerFunction
from .combiner_functions import max_probs as max_probs
from .combiner_functions import min_probs as min_probs
from .combiner_functions import probabilistic_sum as probabilistic_sum
from .combiner_functions import rank_avg as rank_avg
from .combiner_functions import softmax_pooling as softmax_pooling
from .filter_combiner import FilterCombiner as FilterCombiner
