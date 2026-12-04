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

from colt.data import Dataset
from colt.noising.noisers._base import Noiser

from .by import By, _get_by

T = tp.TypeVar("T")


class NoisyDatasetDict(tp.TypedDict):
    noise: list[Noiser]
    intensity: list[float]
    sample: list[tp.Any]
    dataset: list[Dataset]


class NoiseApplier:
    """Applies a Noiser to a dataset across noise intensities and dataset subsets."""

    noises: list[Noiser]

    def __init__(
        self,
        noises: Noiser | tp.Sequence[Noiser],
        *,
        by: tp.Literal["annotation", "image", "category"] | By = "annotation",
        per_entity: bool = True,
    ):
        """Initialize the noise applier to sample from given objects.

        Args:
            noises: A Noise or several Noise. Should be various intesnities of the same Noise.
            by: Over what type of items in the dataset to apply the Noiser to.
                - 'annotation': Apply to a portion of the (ground truth) annotations.
                - 'image': Apply to a portion of the images.
                - 'category': Apply to a portion of the categories.
                Custom functions can be passed, too.
            per_entity: Whether to vary the intra-image, intra-category, etc. noise application. Does not change
                anything if `by` == "annotations".
                Custom functions can be passed, too.
        """
        if isinstance(by, str) and (by not in {"annotation", "image", "category"}):
            msg = f"`by` must be one of 'annotation', 'image', or 'category'. Got '{by}'."
            raise ValueError(msg)

        self.noises = list(noises) if isinstance(noises, tp.Sequence) else [noises]

        self._by_fn = _get_by(by=by)
        self.samples = []
        self.per_entity = per_entity

    def _sample(self, objs: list[T]) -> list[T]:
        """Get the subsample of objects that a Noiser should act on.

        Args:
            objs: The objects to pick from.

        Returns:
            The objects which are candidates for noising.
        """
        raise NotImplementedError

    def _set_sample(self, sample):
        """Sets the thing to use for sampling."""

    def _set_by(self, *, by: str | None = None, fn: tp.Callable | None = None):
        """Enables custom "by functions" to be passed for selecting annotations.

        Args:
            by: One of "annotations", "images", or "categories". Ignored if `fn` is provided.
            fn: The function to use.
        """
        if fn is not None:
            self.fn = fn
            return

        if by == "annotation":
            self.fn = self._call_annotation
        elif by == "image":
            self.fn = self._call_image
        else:
            self.fn = self._call_category

    def __call__(self, ds: dict) -> list[NoisyDatasetDict]:
        """Apply all noisers across all samples to the dataset.

        Args:
            ds: A dictionary of noises, samples, and datasets. See here for more details.

        Returns:
            A list of dictionaries like what was passed in but with more entries.
        """
        if not len(self.samples):
            msg = "`set_samples` must be run prior to calling the noise applier."
            raise RuntimeError(msg)

        datasets = []
        for sample in self.samples:
            self._set_sample(sample)
            for noise in self.noises:
                datasets.append(
                    {
                        "noise": [*ds["noise"], noise],
                        # TODO: Determine if intensities should be summed or if we should leave both
                        "intensity": [
                            *ds["intensity"],
                            ds["intensity"][-1] + (self.get_intensity() * noise.get_intensity()),
                        ],
                        "sample": [*ds["sample"], sample],
                        "dataset": [
                            *ds["dataset"],
                            noise(ds["dataset"][-1], self._by_fn(ds["dataset"][-1], self.per_entity, self._sample)),
                        ],
                    }
                )

        return datasets

    def set_samples(self) -> None:
        """Determines which annotations are passed to this applier's Noiser.

        Enables evaluation of COLT across a single noise severity. Should take a parameter
        that can be one or many in length so that the noiser is applied as such.
        """
        # TODO: Come up with a better name for this method.
        # TODO: Enforce this method being used before calling the applier.
        msg = f"set_samples not implemented for {self.__class__.__name__}"
        raise NotImplementedError(msg)

    def get_intensity(self) -> float:
        """Get the intensity of this Applier."""
        msg = f"get_intensity not implemented for {self.__class__.__name__}"
        raise NotImplementedError(msg)
