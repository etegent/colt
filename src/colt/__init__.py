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
"""A package for correcting object detection predictions and truth to account for label noise.

COLT provides a collection of filters (see `colt.filters`) that process object detection datasets (`colt.data`) to
identify a subset which is estimated to be free of corruption from one of three types of noise:

* Localization Error: Poorly positioned GT labels
* Classification Error: Mis-classified GT labels
* Sparsity Error: Missing annotations

The filters should produce a smaller but higher-quality subset of labels from the original dataset that
yield metrics that are the same as if the labels were of perfect (or "oracle") quality.

## Use as an application

For command line usage, see `colt.cli`, or run `colt filter --help`. For programmatic usage, see `colt.api`
and `colt.config`. A default configuration can be found in `colt.config.default_config`.

## Synthetic benchmarking

For testing COLT filters in "laboratory" like conditions, see the `colt.noising` and `cold.api` modules.
"""

__version__ = "26.11.1"
