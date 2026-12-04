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
"""Noisers which remove annotations to introduce sparsity into a dataset based on some criteria."""

import logging
from collections.abc import Sequence

import typing_extensions as tp

from ._base import NoiseKernel

logger = logging.getLogger(__name__)


class DropOut(NoiseKernel):
    """Drops annotations unconditionally."""

    @tp.override
    def _do_noise(self, ds, anns, rng):
        return [a.id for a in anns], []

    @tp.override
    def get_noise_type(self):
        return "drop all annotations"


class CategoryDropOut(NoiseKernel):
    """Drops annotations whose category belongs to a certain category or set of categories."""

    def __init__(
        self,
        categories: int | str | Sequence[int | str],
    ):
        """Initializes the noiser with the given categories.

        Args:
            categories: The categories to drop.
        """
        super().__init__()
        if isinstance(categories, int | str):
            categories = [categories]

        self.categories = set(categories)

    @tp.override
    def _do_noise(self, ds, anns, rng):
        categories: set[int] = set()
        for c in self.categories:
            try:
                categories.add(ds.truth.get_category(c).id)
            except KeyError:
                msg = f"Category {c} not in dataset's categories, ignoring."
                logger.warning(msg)

        # Annotations that belong to one of the categories are to be removed
        return [ann.id for ann in anns if ann.category_id in categories], []

    @tp.override
    def get_intensity(self):
        return len(self.categories)

    @tp.override
    def get_noise_type(self):
        return "drop num categories"


class AreaOfInterestNoiser(NoiseKernel):
    """Drops annotations that fall outside of an AOI."""


class NearestNeighborNoiser(NoiseKernel):
    """Uses thresholding on nearest-neigbor distances to drop annotations."""
