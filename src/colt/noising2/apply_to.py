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
from colt.data.coco import CocoAnnotation, CocoCategory, CocoImage

__all__ = (
    "SamplerFunc",
    "ApplyToAlias",
    "ApplyToFunction",
    "get_apply_to",
)

T = tp.TypeVar("T")
TAnnotation = tp.TypeVar("TAnnotation", bound=CocoAnnotation)

SamplerFunc: tp.TypeAlias = tp.Callable[[tp.Sequence[T]], tp.Sequence[T]]
ApplyToAlias: tp.TypeAlias = tp.Literal[
    "annotations", "images", "annotations_in_each_image", "categories", "annotations_in_each_category"
]


class ApplyToFunction(tp.Protocol):
    """Functions that apply a sample annotations in a dataset.

    AnnotationSelectors generally group or otherwise select annotations in a dataset, then apply a provided
    sample_fn to selected annotations. For instance, this protocol supports selectors that:

    * Select the annotations corresponding to the first 5 images.
    * Select 20% of annotations from each image.
    * Select one cluster of annotations from each image.
    """

    def __call__(self, ds: Dataset, sample_fn: SamplerFunc) -> list[CocoAnnotation]:
        """Selector the annotations by applying the sample_fn.

        Args:
            ds: The dataset to select from.
            sample_fn: A function to subsample entities, such as images, annotations, or categories.
                A simple example would be a function to selects some percentage of entities uniformly randomly, the
                first k, or all entities.

        Returns:
            List of selected annotations.
        """
        ...


def get_apply_to(by: ApplyToAlias | ApplyToFunction) -> ApplyToFunction:
    """Gets an annotation selector function images, annotations, etc.

    Args:
        by: A callable AnnotationSelector or a pre-made option:

            * `annotations`: Applies the sampler to all annotations.
            * `images`: Applies the sampler to images, then returns all annotations in the sampled images.
            * `annotations_in_each_image`: Applies to the sampler to the annotations in each image separately.
            * `categories`: Applies the sampler to categories, then returns all annotations in the sampled categories.
            * `annotations_in_each_category`: Applies the sampler to the annotations in each category separately.
    """
    if callable(by):
        return by

    if not isinstance(by, str):
        msg = f"`by` must be a string or a callable. Got {type(by)}."
        raise TypeError(msg)

    func_map = {
        "annotations": _annotations,
        "images": _images,
        "annotations_in_each_image": _annotations_in_each_image,
        "categories": _categories,
        "annotations_in_each_category": _annotations_in_each_category,
    }

    try:
        return func_map[by]
    except KeyError as e:
        msg = f"{by} is not a recognized annotation selector. Must be one of {sorted(func_map)}."
        raise ValueError(msg) from e


def _annotations(ds: Dataset, sample_fn: SamplerFunc[CocoAnnotation]) -> list[CocoAnnotation]:
    anns = sample_fn(ds.truth.annotations)
    return anns if isinstance(anns, list) else list(anns)


def _annotations_in_each_image(ds: Dataset, sample_fn: SamplerFunc[TAnnotation]) -> list[CocoAnnotation]:
    anns = []
    for img in ds.truth.images:
        sampled_anns = sample_fn(ds.truth.get_annotations_by_image(img))
        anns.extend(sampled_anns)

    return anns


def _images(ds: Dataset, sample_fn: SamplerFunc[CocoImage]) -> list[CocoAnnotation]:
    anns = []
    sampled_images = sample_fn(ds.truth.images)
    for img in sampled_images:
        sampled_anns = ds.truth.get_annotations_by_image(img)
        anns.extend(sampled_anns)

    return anns


def _annotations_in_each_category(ds: Dataset, sample_fn: SamplerFunc[TAnnotation]) -> list[CocoAnnotation]:
    anns = []
    for cat in ds.truth.categories:
        sampled_anns = sample_fn(ds.truth.get_annotations_by_category(cat))
        anns.extend(sampled_anns)
    return anns


def _categories(ds: Dataset, sample_fn: SamplerFunc[CocoCategory]) -> list[CocoAnnotation]:
    anns = []
    sampled_categories = sample_fn(ds.truth.categories)
    for cat in sampled_categories:
        sampled_anns = ds.truth.get_annotations_by_category(cat)
        anns.extend(sampled_anns)

    return anns
