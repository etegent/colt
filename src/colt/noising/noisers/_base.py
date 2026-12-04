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
from colt.data import Dataset
from colt.data.coco import CocoAnnotation


class Noiser:
    """Noises given annotations."""

    def __init__(self) -> None:
        """Initialize the Noiser with empty noise summary information."""
        self.summary = {}
        self.applier_intensity: float | int = None

    def __call__(
        self,
        ds: Dataset,
        anns: list[CocoAnnotation],
    ) -> Dataset:
        """Decide on annotations to drop and those to add.

        Args:
            ds: The dataset to noise.
            anns: The annotations that the noise will be applied to.

        Returns:
            The Noised dataset. It is a copy of the dataset that was passed in.
        """
        anns_to_drop, anns_to_add = self._do_noise(ds, anns)
        return self.noise_dataset(ds, anns_to_drop, anns_to_add)

    def _do_noise(
        self, ds: Dataset, anns: list[CocoAnnotation]
    ) -> tuple[list[int] | list[CocoAnnotation], list[CocoAnnotation]]:
        """Do the noising."""
        raise NotImplementedError

    def get_summary(self) -> dict:
        """Get a summary on the dropped/added annotations."""
        return self.summary

    def __repr__(self):
        """String representation that shows how this `Noiser` was instantiated."""
        attributes = ", ".join(f"{k}={v}" for k, v in self.__dict__.items() if k[0] != "_")
        return f"{self.__class__.__qualname__}({attributes})"

    def get_intensity(self) -> float | int:
        """Get the intensity of this noiser for comparison with other instances of it."""
        return 1

    def get_noise_type(self) -> str:
        """Get description of noise type for relation to noise intensity."""
        raise NotImplementedError

    @staticmethod
    def noise_dataset(
        ds: Dataset,
        anns_to_drop: list[int] | list[CocoAnnotation],
        anns_to_add: list[CocoAnnotation],
    ) -> Dataset:
        """Noise the dataset by dropping/adding annotations.

        Args:
            ds: The dataset to drop/add annotations from/to.
            anns_to_drop: List of annotations or ids to be dropped from the dataset.
            anns_to_add: List of annotations to be added to the dataset.

        Returns:
            The mutated dataset. It is a copy the passed-in dataset.

        Note:
            There is no notion of mutating annotations. To do this, have the original annotation
            present in the "to drop" list, and the modified one in the "to add" list. The dropping
            will occur first, so no ID conflict will arise.
        """
        ann_ids_to_drop = []
        for ann in anns_to_drop:
            if isinstance(ann, int):
                ann_ids_to_drop.append(ann)
                continue
            ann_ids_to_drop.append(ann.id)

        new_ds = ds.remove_slice(truth_ids=ann_ids_to_drop, in_place=False)
        new_ds = new_ds.add_slice(truth_anns=anns_to_add, in_place=True)
        return new_ds
