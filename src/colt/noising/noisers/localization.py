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
"""Noisers which perturb annotations' localiztion."""

import copy
import random
import time
from collections.abc import Sequence
from functools import partial

import typing_extensions as tp

from ._base import Noiser


# TODO: Either make this able to scale and shift or move to separate classes
class BoxJitterer(Noiser):
    """Apply jittering to annotations' location, size, or both."""

    def __init__(
        self,
        scale_amount: float | Sequence[float] = (0.05, 2),
        shift_amount: float | Sequence[float] = (-25, 25),
        seed: int | None = None,
        do_scale: bool = False,
        do_shift: bool = False,
        direction: tp.Literal["x", "y", "xy"] = "xy",
        check_bounds: bool = True,
    ):
        """Instantiate the jitterer.

        Args:
            scale_amount: The amount of scaling to apply.
                It is relative to the annotations' width/height, not absolute.
            shift_amount: The amount of shifting to apply.
                It is an absolute measure of the amount.
            seed: The random seed.
            do_scale: Whether to scale the annotations' height/width. Can only be True if `do_shift` is False.
            do_shift: Whether to shift the annotations' x/y. Can only be True if `do_scale` is False.
            direction: The direction to apply the scaling/shifting.
            check_bounds: Whether to limit scaling/shifting to prevent annotations from going out-of-bounds in an image.
        """
        # TODO: Maybe implement rotation perturbations?
        # This should be mostly covered by using center pixels.
        # TODO: What if annotations are already out-of-bounds?
        # I think just ignore them, o.w. they'd be put in-bounds
        super().__init__()
        if not (do_scale or do_shift):
            msg = "One of `do_scale` or `do_shift` must be provided."
            raise ValueError(msg)

        if do_scale and do_shift:
            msg = "Only one of `do_scale` or `do_shift` can be provided."
            raise ValueError(msg)

        self.scale_amount = scale_amount
        self.shift_amount = shift_amount
        self.do_scale = do_scale
        self.do_shift = do_shift
        self.direction = direction
        self.check_bounds = check_bounds

        if seed is None:
            self.seed = int(time.time())
        else:
            self.seed = seed

        self.seed = seed
        self._rng = random.Random(self.seed)

        if isinstance(scale_amount, Sequence):
            self._scale = partial(self._rng.uniform, *self.scale_amount)
        elif isinstance(scale_amount, float | int):
            self._scale = lambda: scale_amount
        else:
            msg = "`scale_intensity` must be a sequence of numbers or a single number."
            raise TypeError(msg)

        if isinstance(shift_amount, Sequence):
            self._shift = partial(self._rng.uniform, *self.shift_amount)
        elif isinstance(shift_amount, float | int):
            self._shift = lambda: shift_amount
        else:
            msg = "`shift_intensity` must be a sequence of numbers or a single number."
            raise TypeError(msg)

    def _do_noise(self, ds, anns):
        anns_to_drop = []
        anns_to_add = []
        for ann in anns:
            img = ds.truth.get_image(ann.image_id)
            new_ann = copy.deepcopy(ann)
            new_x, new_y, new_w, new_h, *rest = new_ann.bbox

            if self.do_shift:
                if "x" in self.direction:
                    new_x += self._shift()
                if "y" in self.direction:
                    new_y += self._shift()

            if self.do_scale:
                if "x" in self.direction:
                    new_w *= self._scale()
                if "y" in self.direction:
                    new_h *= self._scale()

            if (img.width is None) or (img.height is None):
                pass

            elif self.check_bounds:
                new_x = max(new_x, 0)
                if (new_x + new_w) > img.width:
                    new_x = img.width

                new_y = max(new_y, 0)
                if (new_y + new_h) > img.height:
                    new_y = img.height

            new_ann.bbox = [new_x, new_y, new_w, new_h, *rest]
            anns_to_drop.append(ann)
            anns_to_add.append(new_ann)

        return anns_to_drop, anns_to_add

    @tp.override
    def get_intensity(self):
        if self.do_scale:
            if not isinstance(self.scale_amount, Sequence):
                return abs(1 - self.scale_amount)

            l_intensity = abs(1 - self.scale_amount[0])
            r_intensity = abs(1 - self.scale_amount[1])

            return max(l_intensity, r_intensity)

        if not isinstance(self.shift_amount, Sequence):
            return abs(self.shift_amount)

        l_intensity = abs(self.shift_amount[0])
        r_intensity = abs(self.shift_amount[1])

        return max(l_intensity, r_intensity)

    @tp.override
    def get_noise_type(self):
        if self.do_scale:
            return "bbox scale"
        return "bbox shift"


class PointPlacer(Noiser):
    """Turns annotations' into single points that to minimize overlap with nearby annotations."""
