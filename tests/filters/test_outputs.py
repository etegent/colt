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
from colt.combiners import max_probs
from colt.filters import DonutFilter, FilterOutput


def test_normalization(synthetic_dataset_lite):
    filter1 = DonutFilter(80)

    outputs = []
    filter_output = filter1(synthetic_dataset_lite)
    filter_output.pred_weights = 0.5
    filter_output.pred_drop_prob[0] = 10
    outputs.append(filter_output)
    many = FilterOutput.from_many(outputs, max_probs, True)

    # when we mormalize with just 1 filter it will always be 1
    assert many.pred_drop_prob[0] == 10

    # when not normalizing we expect the output of the first term
    # to just be half of 10
    many2 = FilterOutput.from_many(outputs, max_probs, False)
    assert many2.pred_drop_prob[0] == 5
