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
import typing_extensions as tp

from colt.noising.noisers._base import Noiser

from .dists import UniformDistribution
from .probabilistic import ProbabilisticNoiseApplier


class AllNoiseApplier(ProbabilisticNoiseApplier):
    """Applies a Noiser to every element in the dataset."""

    def __init__(
        self,
        noises: Noiser | tp.Sequence[Noiser],
        *,
        by: tp.Literal["annotation", "image", "category"] = "annotation",
    ):
        """Instantiate the applier.

        Args:
            noises: A Noise or several Noise. Should be various intesnities of the same Noise.
            by: Over what type of items in the dataset to apply the Noiser to.
                - 'annotation': Apply to a portion of the (ground truth) annotations.
                - 'image': Apply to a portion of the images.
                - 'category': Apply to a portion of the categories.
        """
        super().__init__(noises, UniformDistribution(1.0), by=by)
