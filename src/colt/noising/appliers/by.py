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
from colt.data.coco import CocoAnnotation

T = tp.TypeVar("T")


class By(tp.Protocol):
    """Common signature shared by all "by" functions."""

    def __call__(
        self,
        ds: Dataset,
        per_entity: bool,
        sample_fn: tp.Callable[[list[T]], list[T]],
    ) -> list[CocoAnnotation]:
        """Call the by function.

        Args:
            ds: The dataset to select from.
            per_entity: Whether to do selection on each entity or over all the entities.
            sample_fn: The function that chooses which entities to select from.

        Returns:
            List of selected annotations.
        """
        ...


def _by_annotation(
    ds: Dataset,
    per_entity: bool,
    sample_fn: tp.Callable[[list[T]], list[T]],
) -> list[CocoAnnotation]:
    anns = sample_fn(ds.truth.annotations)
    return anns


def _by_image(
    ds: Dataset,
    per_entity: bool,
    sample_fn: tp.Callable[[list[T]], list[T]],
) -> list[CocoAnnotation]:
    anns = []

    if per_entity:
        for img in ds.truth.images:
            sampled_anns = sample_fn(ds.truth.get_annotations_by_image(img))
            anns.extend(sampled_anns)

        return anns

    sampled_images = sample_fn(ds.truth.images)

    for img in sampled_images:
        sampled_anns = ds.truth.get_annotations_by_image(img)
        anns.extend(sampled_anns)

    return anns


def _by_category(
    ds: Dataset,
    per_entity: bool,
    sample_fn: tp.Callable[[list[T]], list[T]],
) -> list[CocoAnnotation]:
    anns = []

    if per_entity:
        for cat in ds.truth.categories:
            sampled_anns = sample_fn(ds.truth.get_annotations_by_category(cat))
            anns.extend(sampled_anns)

        return anns

    sampled_categories = sample_fn(ds.truth.categories)

    for cat in sampled_categories:
        sampled_anns = ds.truth.get_annotations_by_category(cat)
        anns.extend(sampled_anns)

    return anns


def _get_by(by: str | By) -> By:
    """Gets a "by" function based for images, annotations, etc. or custom functionality.

    Args:
        by: One of "annotations", "images", "categories", or a function that returns a `By`.
        *args: Positional rguments to pass to (a custom) `By`.
        **kwargs: Keyword arguments to pass to (a custom) `By`.
    """
    if not isinstance(by, str):
        return by

    if by == "annotation":
        return _by_annotation
    elif by == "image":
        return _by_image
    return _by_category
