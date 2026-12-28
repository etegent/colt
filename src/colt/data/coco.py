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
"""A collection of dataclasses for COCO-style Datasets.

These dataclasses are for programmatic manipulation of COCO formatted datasets and their annotations
in a typesafe and autocomplete-friendly manner.
"""

import contextlib
import copy
import logging
import warnings
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from itertools import compress, groupby, pairwise
from numbers import Real
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import typing_extensions as tp
from matplotlib import transforms as mtransforms
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
from tqdm.auto import tqdm

from .utils import DataclassIOMixin, PathLike, first_invalid_path_segment
from .utils import image_loaders as il

if tp.TYPE_CHECKING:
    from matplotlib.artist import Artist


__all__ = (
    "Coco",
    "CocoAnnotation",
    "CocoImage",
    "CocoInfo",
    "CocoLicense",
)

COMMON_COCO_PATH_CORRECTIONS = {
    "images.acquisitionData": "acquisition_data",
    "images.acquisitionData.acquisitionTimeEarliest": "acquisition_time_earliest",
    "images.acquisitionData.acquisitionTimeLatest": "acquisition_time_latest",
}


logger = logging.getLogger(__name__)

CategorySpec: tp.TypeAlias = tp.Union[str, int, complex, "CocoCategory"]
ImageSpec: tp.TypeAlias = tp.Union[PathLike, int, complex, "CocoImage"]


class HiddenFields(Enum):
    """The hidden fields of the Coco class."""

    IMAGE_ID_TO_OBJ = "__image_id_to_obj"
    IMAGE_PATH_TO_OBJ = "__image_path_to_obj"
    IMAGE_ID_TO_ANNOT_IDS = "__image_id_to_annot_ids"
    CAT_ID_TO_OBJ = "__cat_id_to_obj"
    CAT_NAME_TO_OBJ = "__cat_name_to_obj"
    ANNOT_ID_TO_OBJ = "__annot_id_to_obj"


@dataclass
class CocoInfo(DataclassIOMixin):
    """Programmatic representation of a COCO dataset's Information object."""

    # REQUIRED
    version: str = "1"
    """REQUIRED version information for this dataset"""
    date_created: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    """REQUIRED date this annotation file was created"""

    # OPTIONAL
    year: int | None = None
    """OPTIONAL year for this dataset"""
    description: str | None = None
    """OPTIONAL human-readable summary of the imagery in the dataset"""
    contributor: str | None = None
    """OPTIONAL contributors (as a single string) to this annotation set"""
    url: str | None = None
    """OPTIONAL url for the annotation set or related to its contributors"""
    metadata: dict | None = None
    """OPTIONAL general field that was added by Etegent to store miscellaneous data"""


@dataclass
class CocoImageAcquisitionData(DataclassIOMixin):
    """All comments are copied directly from the coco pdf outlines.

    This attribute is allowed and potentially will have foreign fields
    """

    gsd: list[float] | None = None
    """RECOMMENDED | The ground sample distance (GSD) in the horizontal and vertical direction (in pixel space).

    MUST be in meters / pixel
    """
    metadata: dict | None = None
    """Etegent added field to hold general or miscellaneous data"""


@dataclass
class CocoImage(DataclassIOMixin):
    """A programmatic representation of a COCO Image."""

    # REQUIRED
    id: int
    """REQUIRED unique integer id of the image."""
    file_name: str
    """REQUIRED name of the file for this image."""

    acquisition_data: CocoImageAcquisitionData | None = field(default_factory=CocoImageAcquisitionData)

    # OPTIONAL
    width: int | None = None
    """OPTIONAL image's width in pixels"""
    height: int | None = None
    """OPTIONAL image's height in pixels"""
    license: str | None = None
    """OPTIONAL ID corresponding to a license ID in the root licenses object"""
    flickr_url: str | None = None
    """OPTIONAL url for this image hosted by flickr"""
    coco_url: str | None = None
    """OPTIONAL url for this image hosted by cocodataset.org

    For true MS COCO sourced images only
    """
    date_captured: str | None = None
    """OPTIONAL date of capture for this image"""
    metadata: dict | None = None
    """OPTIONAL general field that was added by Etegent to store miscellaneous data"""


@dataclass
class CocoCategory(DataclassIOMixin):
    """A programmatic representation of a COCO Category."""

    # REQUIRED
    id: int
    """REQUIRED category ID. By convention in MS COCO category IDs start at 1"""
    name: str
    """REQUIRED name for the category"""

    # OPTIONAL
    supercategory: str | None = None
    """OPTIONAL name of the category's supercategory"""
    keypoints: list[str] | None = None
    """OPTIONAL string labels for each keypoint, for example ['point1', 'point2',...]"""
    skeleton: list[list[int]] | None = None
    """OPTIONAL node connections for keypoints"""
    metadata: dict | None = None
    """OPTIONAL general field that was added by Etegent to store miscellaneous data"""


@dataclass
class CocoAnnotation(DataclassIOMixin):
    """A programmatic representation of a COCO Annotation."""

    # REQUIRED
    id: int
    """REQUIRED unique integer ID for the annotation. This field SHOULD start at 1."""
    image_id: int
    """REQUIRED integer ID of the image containing this annotation.

    A corresponding entry containing the image's metadata MUST exist in the root images object.
    """
    category_id: int
    """REQUIRED integer ID of the category of the object identified by this annotation.

    A corresponding category entry for this ID MUST exist in the root categories object.
    """
    bbox: list[int] | list[float] | np.ndarray

    """REQUIRED image aligned bounding box coordinates of object in format [x, y, width, height]"""
    iscrowd: tp.Literal[0, 1]
    """REQUIRED flag denoting if this annotation is a crowd containing multiple instances of objects in the category"""

    segmentation: list[list[float]] | None = None
    """OPTIONAL segmentation mask for the object.

    From MS COCO: The segmentation format depends on whether the instance represents a single object
    (iscrowd=0 in which case polygons are used) or a collection of objects (iscrowd=1 in which case RLE is used).
    Note that a single object (iscrowd=0) may require multiple polygons, for example if occluded. For the polygon
    option the expected format is [[x1, y1, x2, y2, ...]]. For cases where the object is occluded the format would
    be [[x1, y1, ...],[x1, y1, ...]]. The definition for the RLE segmentation mask format is outline in the comments
    for MS COCO's mask API. If segmentation data is not available for this object include the objects bounding box
    points in this format.
    """
    area: Real | None = None
    """OPTIONAL calculated pixel area of the object"""
    keypoints: list[Real] | None = None
    """OPTIONAL keypoint coordinates.

    The format should be [x1, y1, v1, ...] where v is a visibility flag in which 0 indicates
    that a keypoint is obscured. These coordinates MUST correspond to the named coordinates in the corresponding
    category entry.
    """
    num_keypoints: int | None = None
    """OPTIONAL number of keypoints in the keypoints field.

    This field MUST be included IF the keypoints field is present.
    """
    class_confidences: list[dict[str, float]] | None = None
    """OPTIONAL probability vectors for each category

    A list of confidence scores per class, where for each class there is a dictionary of size one with
    the key being the class name and the key being the confidence score. Ex. [{"car": 0.412309},{...}]
    """
    metadata: dict | None = None
    """OPTIONAL general field that was added by Etegent to store miscellaneous data"""

    @property
    def aspect_ratio(self) -> Real:
        """Aspect ratio of the annotation's bounding box.

        This is computed as max(w,h) / min(w,h).
        """
        wh = self.bbox[2:4]
        return max(wh) / min(wh)

    @property
    def box_area(self) -> Real:
        """Area of the annotation bounding box in pixels."""
        return self.bbox[2] * self.bbox[3]

    def __post_init__(self):
        """Finish instantiating the dataclass after initialization."""
        # Convert boolean iscrowd to 0/1
        if isinstance(self.iscrowd, bool):
            # noinspection PyTypeChecker
            self.iscrowd = 1 if self.iscrowd else 0

        if self.keypoints is not None and self.num_keypoints is None:
            warnings.warn(f"Annotation id {self.id} has a keypoints field, but num_keypoints was not set", stacklevel=2)
            self.num_keypoints = len(self.keypoints) // 3

        if self.area is None:
            self.area = self.box_area


@dataclass
class CocoLicense(DataclassIOMixin):
    """Programmatic representation of a COCO license object."""

    id: int
    """REQUIRED unique ID for the license"""
    name: str
    """REQUIRED string name for the license, for example 'Attribution License'"""
    url: str
    """REQUIRED string URL for the full text of the license"""
    metadata: dict | None = None
    """OPTIONAL general field that was added by Etegent to store miscellaneous data"""


class CocoWeakAccessor:
    """Base class for Coco "accessor" classes.

    An accessor class is essenitally an in-class namespace to organize functions.
    """

    _inst: "Coco"

    def __init__(self, inst: "Coco") -> None:
        if type(self) is CocoWeakAccessor:
            raise TypeError("Cannot instantiate abstract class 'CocoWeakAccessor'.")
        self._inst = weakref.proxy(inst)

    def __deepcopy__(self, memo) -> None:
        """Refuse to provide a copy.

        Accessor classes should deepcopy to `None`.
        We can then just rely on the external lazy logic.
        """
        return


def _get_fig_ax(ax=None, fig_kwargs=None, other_defaults=None) -> tuple[Figure, Axes]:
    if ax is None:
        fig_kwargs = fig_kwargs or {}
        other_defaults = other_defaults or {}
        fig_kwargs = {"layout": "constrained", **other_defaults, **fig_kwargs}
        return plt.subplots(**fig_kwargs)

    return ax.get_figure(), ax


def _get_max_displayable_shape_px(ax: Axes):
    fig = ax.get_figure()

    if fig is None:
        msg = "Orphaned axes (Axes with no Figure or subfigure) are not supported"
        raise ValueError(msg)

    # Force matplotlib to determine the figure layout.
    fig.canvas.draw()
    # bbox_inches is the bounding box of the Axes in inches.
    #  The chain is: get Axes bounding box in "display units", then apply a transformation
    #  which maps "display units" to "figure inches" units, so that the final Bbox has one
    #  corner at (0, 0) and the opposite at (width, height) in inches.
    bbox_inches = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())

    max_renderable_width_px = int(bbox_inches.width * fig.dpi)
    max_renderable_height_px = int(bbox_inches.height * fig.dpi)
    return max_renderable_width_px, max_renderable_height_px


def _get_resample_factor_for_axes(ax: Axes, im_shape: tuple[int, int]):
    """Compute the resample factor for a given image that preserves aspect ratio without overdrawing.

    The returned resample factor is always contained in (0, 1].

    Example:
        For instance, if the target Axes renders at (500, 500) pixels and the image has shape (1000, 2000)
        this will return a resample factor of 0.25, thus encouraging that the image be resized (250, 500) to preserve
        its aspect ratio without plotting more pixels than will be rendered.
    """
    im_w, im_h = im_shape
    max_w, max_h = _get_max_displayable_shape_px(ax)
    # Take smaller of the ratios and 1.0 to avoid upsampling the source image.
    return min(max_w / im_w, max_h / im_h, 1.0)


class CocoViz(CocoWeakAccessor):
    def _plot_box_types(
        self,
        image,
        ann: CocoAnnotation,
        rect_kwargs: dict,
        handles: dict,
        ax: Axes,
        rotation_direction: str,
        center_radius: float,
        radius: float,
        box_type: tp.Container[str] | str,
        offset_x=0,
        offset_y=0,
    ):
        """Try all the box types and apply the ones found.

        Returns:
            The tuple (dict[int, Artist], ax, list[Artist]). The first element is a mapping of category IDs to artists,
                such as bounding boxes or ellipses. Used for rendering a legend. The second element is the Axes
                with (possibly) new artists drawn on it. The third element is a list of all artists that were added
                by the function.
        """
        added_artists: list[Artist] = []

        if isinstance(box_type, str):
            box_type = (box_type,)

        try:
            _rbbox = ann.bbox_rotated
            can_use_rbbox = None not in _rbbox and len(_rbbox) == 5
        except Exception:
            can_use_rbbox = False

        try:
            _kpts = ann.keypoints_line_sample
            can_use_poly = None not in _kpts and len(_kpts) == 8
        except Exception:
            can_use_poly = False

        can_use_aa = len(ann.bbox) == 4

        if "xyxy" in box_type and can_use_aa:
            x1, y1, x2, y2 = ann.bbox  # This is top left corner, bottom right corner
            x1 -= offset_x
            x2 -= offset_x
            y1 -= offset_y
            y2 -= offset_y
            handle = Rectangle((x1, y1), abs(x2 - x1), abs(y2 - y1), **rect_kwargs)
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "xywh" in box_type and can_use_aa:
            x, y, w, h = ann.bbox  # This is top left corner, width, and height
            x -= offset_x
            y -= offset_y
            handle = Rectangle((x, y), w, h, **rect_kwargs)
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "cxcywh" in box_type and can_use_aa:
            x, y, w, h = ann.bbox  # assumes this is center xy, width, and height
            x -= offset_x
            y -= offset_y
            handle = Rectangle(
                xy=(x - w * 0.5, y - h * 0.5),
                width=w,
                height=h,
                **rect_kwargs,
            )
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "cxcywha" in box_type and can_use_rbbox:
            x, y, w, h, a = ann.bbox_rotated  # assumes this is center xy, width, and height
            x -= offset_x
            y -= offset_y

            if rotation_direction == "ccw":
                a *= -1
            handle = Rectangle(
                xy=(x - w * 0.5, y - h * 0.5),
                width=w,
                height=h,
                angle=a,
                rotation_point="center",
                **rect_kwargs,
            )
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "xywha" in box_type and can_use_rbbox:
            x, y, w, h, a = ann.bbox_rotated  # This is top left corner, width, height and angle
            x -= offset_x
            y -= offset_y
            if rotation_direction == "ccw":
                a *= -1
            handle = Rectangle(
                xy=(x, y),
                width=w,
                height=h,
                angle=a,
                rotation_point="center",
                **rect_kwargs,
            )

            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "center" in box_type and can_use_aa:
            # Plot a circle centered around each target
            try:
                img = self._inst.get_image(image)
                gsd = img.acquisition_data.gsd
            except Exception:
                print("coco dataset has no acquisition_data attribute. Using gsd = [1,1]")
                gsd = [1, 1]

            x, y, w, h = ann.bbox
            x -= offset_x
            y -= offset_y
            handle = Ellipse(
                (x + 0.5 * w, y + 0.5 * h),
                center_radius / gsd[0],
                center_radius / gsd[1],
                **rect_kwargs,
            )
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "ellipse" in box_type and can_use_aa:
            try:
                img = self._inst.get_image(image)
                gsd = img.acquisition_data.gsd
            except Exception:
                print("coco dataset has no acquisition_data attribute. Using gsd = [1,1]")
                gsd = [1, 1]

            x, y, w, h = ann.bbox
            x -= offset_x
            y -= offset_y
            handle = Ellipse(
                (x + 0.5 * w, y + 0.5 * h),
                radius / gsd[0],
                radius / gsd[1],
                **rect_kwargs,
            )
            handles[ann.category_id] = handle
            added_artists.append(handle)
            ax.add_patch(handle)

        if "polygon" in box_type and can_use_poly:
            if rotation_direction == "ccw":
                # Mirrow about the x axis
                polygon = np.array(ann.keypoints_line_sample).reshape(-1, 2)
                polygon[:, 0] -= offset_x
                polygon[:, 1] -= offset_y
                cxcy = np.mean(polygon, axis=0)
                polygon = polygon - cxcy
                polygon[:, 1] *= -1
                polygon = polygon + cxcy
                ann.keypoints_line_sample = polygon.ravel()

            rotated_polygon = np.hstack([ann.keypoints_line_sample, ann.keypoints_line_sample[:2]]).reshape(-1, 2)
            rotated_polygon[:, 0] -= offset_x
            rotated_polygon[:, 1] -= offset_y

            del rect_kwargs["fill"]
            (handle,) = ax.plot(rotated_polygon[:, 0], rotated_polygon[:, 1], **rect_kwargs)
            added_artists.append(handle)
            handles[ann.category_id] = handle

        return handles, ax, added_artists

    def image(
        self,
        image: ImageSpec,
        *,
        image_loader: str | type[il.ImageLoader] = "auto",
        resample_factor: float | None = None,
        show_annotations=True,
        ax: Axes | None = None,
        fig_kwargs=None,
        greyscale=False,
        annotation_kwargs=None,
        annotation_filter: Callable[[CocoAnnotation], bool] | None = None,
        box_type: Container[str] = ("xywh",),
        radius: float = 10,
        center_radius: float = 10,
        rotation_direction: str = "ccw",
        binary_label: bool = False,
        color_by_score: bool = False,
        image_loader_config_options: dict | None = None,
    ):
        """Visualize an image in the dataset.

        Args:
            image: The image to visualize. Can be its ID, file-path, an instance, or its index.
            image_loader: Name of an image loader (e.g. "rasterio") or "auto" to select one automatically based
                on the file-path. Can also be an ImageLoader type.
            resample_factor: Resampling factor to use for the image. Values between (0, 1) will result in a lower
                resolution image. Use None to compute based on the figure and Axes size. (Default: `None`)
            show_annotations: Flag to draw annotations on the image (if any).
            ax: Optional pre-existing Axes to draw onto.
            fig_kwargs: If ``ax is None``, extra kwargs to `plt.subplots()`, e.g. `{"figsize": (8, 8)}`
            greyscale: Flag to force greyscale imagery
            annotation_kwargs:
              Optional dictionary of kwargs that define the `matplotlib.patches.Rectangle` properties
              of each annotation.
            annotation_filter:
              Optional predicate to filter displayed annotations.
            box_type: The format to plot
                xyxy: (x0, y0, x1, y1) in absolute floating points coordinates. Only support when bbox attribute
                available.
                xywh: (x0, y0, w, h) in absolute floating points coordinates. Only support when bbox attribute
                available.
                cxcywh: (xc, yc, w, h) in absolute floating points coordinates. Only support when bbox attribute
                available.
                        (xc, yc) is the center of the rotated box
                xywha:  (x0, y0, w, h, a) in absolute floating points coordinates. Only supported when bbox_rotated
                attribute available.
                        (x0, y0) is the top-left point of the rotated box, and the angle `a` is in degrees
                        counter-clockwise (CCW).
                cxcywha: (xc, yc, w, h, a) in absolute floating points coordinates. Only supported when bbox_rotated
                attribute available.
                         (xc, yc) is the center of the rotated box, and the angle `a` is in degrees CCW.
                center:  (xc, yc) in absolute floating points coordinates. Plots a circle at the center of the target.
                Only supported when bbox_rotated attribute available.
                ellipse: (xc, yc, w, h, a) in absolute floating points coordinates. Only supported when bbox_rotated
                attribute available.
                polygon: [x0,y0,x1,y1,x2,y2,x3,y3]
            radius: Outer radius of a circle around the target. Default is 10.
            center_radius: Inner radius of a circle around the target. Default is 10.
            rotation_direction: Rotation direction, when handling rotated boxes. Should be one of {'ccw', 'cw'}.
            binary_label: Binarize the label colors. This is useful when merging detections and ground truth labels.
            color_by_score: Flag to use color to convey confidence, not category.
            image_loader_config_options: Optional dictionary of options to forward to `image_loaders.config_context()`,
                such as `rasterio_resampling` or `remap`.

        Returns:
            The tuple (figure, Axes) that the image was drawn to.
        """
        file_name = self._inst.get_image(image).file_name
        loader = il.get_image_loader(image_loader, file_name)

        fig, ax = _get_fig_ax(ax, fig_kwargs)
        # Add the title and remove the axis early so that dynamic resampling has more information on Axes size
        #  and available space for the image pixels.
        ax.set_title(Path(file_name).name)
        ax.set_axis_off()

        if resample_factor is None:
            im_w, im_h = loader.get_image_shape(file_name)
            resample_factor = _get_resample_factor_for_axes(ax, (im_w, im_h))

        with il.config_context(**(image_loader_config_options or {})):
            img_data = loader.load(file_name, resample_factor=resample_factor)

        if greyscale:
            img_data = img_data.convert("L")
            ax.imshow(img_data, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_data)

        annotations = list(filter(annotation_filter, self._inst.get_annotations_by_image(image)))
        if show_annotations and annotations:
            if color_by_score:
                scores = [ann.metadata["score"] for ann in annotations]
                # TODO: Use min/max score across the whole dataset for consistency between images.
                min_score, max_score = min(scores), max(scores)

                # Add a colorbar only for the case where we use the colorbar for scores.
                score_mapper = ScalarMappable(norm=Normalize(vmin=min_score, vmax=max_score), cmap=plt.colormaps["bwr"])
                fig.colorbar(score_mapper, ax=ax, label="Score", orientation="vertical")

            cm = plt.colormaps["hsv"].resampled(len(self._inst.categories) + 1)
            cat_id_to_color = {category.id: cm(i) for i, category in enumerate(self._inst.categories)}
            handles = {}
            for ann in annotations:
                if self._inst.get_category(ann.category_id).name == "detection":
                    linestyle = "dashed"
                    color = "r"
                else:
                    linestyle = "solid"
                    color = "y"

                if color_by_score:
                    with contextlib.suppress(Exception):
                        color = score_mapper.to_rgba(ann.metadata["score"])
                elif not binary_label:
                    color = cat_id_to_color[ann.category_id]

                rect_kwargs = {
                    "fill": False,
                    "color": color,  # multi-color or binary label
                    "linestyle": linestyle,
                    "label": self._inst.get_category(ann.category_id).name,
                    **(annotation_kwargs or {}),
                }

                handles, ax, new_artists = self._plot_box_types(
                    image, ann, rect_kwargs, handles, ax, rotation_direction, center_radius, radius, box_type
                )

                # Adjust the rendered artists to have the correct (post resampled) data coordinates.
                for artist in new_artists:
                    artist.set_transform(mtransforms.Affine2D().scale(resample_factor) + ax.transData)

            ax.legend(handles=list(handles.values()))

        return fig, ax


class CocoIter(CocoWeakAccessor):
    @property
    def images_and_annotations(self):
        for im in self._inst.images:
            yield im, self._inst.get_annotations_by_image(im)

    @property
    def images(self):
        """The CocoImage instances."""
        return iter(self._inst.images)

    @property
    def image_ids(self):
        """The IDs of CocoImages."""
        for im in self._inst.images:
            yield im.id

    @property
    def annotations(self):
        """The CocoAnnotation instances."""
        return iter(self._inst.annotations)

    @property
    def annotation_ids(self):
        """The IDs of CocoAnnotations."""
        for ann in self._inst.annotations:
            yield ann.id

    @property
    def image_paths(self):
        """File paths of CocoImages."""
        for im in self._inst.images:
            yield im.file_name

    @property
    def category_ids(self):
        """The IDs of categories."""
        for cat in self._inst.categories:
            yield cat.id

    @property
    def category_names(self):
        """Names of categories."""
        for cat in self._inst.categories:
            yield cat.name


@dataclass
class Coco(DataclassIOMixin):
    """A programmatic representation of a COCO dataset.

    This exposes the same top-level attributes as the standard COCO format, but uses internally managed
    indices to speed along certain operations.

    Many additional methods are made available to add/remove/alter/filter entries, merge + split datasets,
    visualize entries, and so on. Many operations will include an ``in_place`` flag and most operations
    will return the affected instance, providing a fluent interface.

    ## Creating one

    There are multiple options to create a Coco instance:

    - If you have a JSON coco file, you can use ``cc = Coco.from_json_file(pth)``

      - If you have a JSON file with predictions, you can use ``Coco.from_predictions(truth_path, pred_path)``.

    - COCO instances can be constructed programmatically::

        cc = Coco()
        for cat_info in [...]:
            cc.add_category_from_kwargs(...)
        for img_info in [...]:
            cc.add_image_from_kwargs(...)
        for ann_info in [...]:
            cc.add_annotations_from_kwargs(...)

    - If a COCO instance already exists, it can split up or merged with another::

        random_subset_cc = my_coco.sample(10, how="image")
        subset_of_images_cc = my_coco.slice(images=[...])
        train_cc, val_cc, test_cc = my_coco.random_split([0.7, 0.2, 0.1])
        val_and_test_cc = val_cc.append(test_cc)

    - COCO datasets can be created randomly using the `rand` accessor::

        cc = Coco()
        cc.rand.set_rng(seed).categories(10).images(100).annotations(clutter_pct=0.1, average_occupany=25)

    - COCO datasets can also be formed from image folders::

        cc = Coco.from_image_folder(pth_to_folder, make_annotations=True)
    """

    _image_factory: tp.ClassVar[Callable] = CocoImage
    _annot_factory: tp.ClassVar[Callable] = CocoAnnotation
    _cat_factory: tp.ClassVar[Callable] = CocoCategory

    #  IDEA: Make these lists properties. We'd maintain a dict of ID: obj for each,
    #  the getter would be something like `return list(dict.values())`, the setter would
    #  build the dictionary from the provided list. Using a tuple might be preferable since it reflects
    #  that the underlying store can't have its size/order changed. Even with a tuple, you could
    #  modify elements of the collection, just not append items and such.
    info: CocoInfo = field(default_factory=CocoInfo)
    """Describes high level information on the dataset"""
    images: list[CocoImage] = field(default_factory=list)
    """Describes the metadata for the images in the dataset"""
    categories: list[CocoCategory] = field(default_factory=list)
    """Describes the categories present in the dataset's annotations"""
    annotations: list[CocoAnnotation] = field(default_factory=list)
    """Describes the annotations present in the images of the dataset"""
    licenses: list[CocoLicense] = field(default_factory=list)
    """Describes the licenses for images in this dataset"""

    @property
    def _image_id_to_obj_map(self) -> dict[int, CocoImage]:
        hidden_key = HiddenFields.IMAGE_ID_TO_OBJ.value
        if not hasattr(self, hidden_key):
            _map = {img.id: img for img in self.images}
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def _image_path_to_obj_map(self) -> dict[str, CocoImage]:
        hidden_key = HiddenFields.IMAGE_PATH_TO_OBJ.value
        if not hasattr(self, hidden_key):
            _map = {img.file_name: img for img in self.images}
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def _image_id_to_annot_ids_map(self) -> dict[int, set[int]]:
        hidden_key = HiddenFields.IMAGE_ID_TO_ANNOT_IDS.value
        if not hasattr(self, hidden_key):
            # N.B. Avoid defaultdict(set) because we _could_ have empty images.
            _map = {image.id: set() for image in self.images}
            for annot in self.annotations:
                _map[annot.image_id].add(annot.id)
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def _annot_id_to_obj_map(self) -> dict[int, CocoAnnotation]:
        hidden_key = HiddenFields.ANNOT_ID_TO_OBJ.value
        if not hasattr(self, hidden_key):
            _map = {ann.id: ann for ann in self.annotations}
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def _cat_id_to_obj_map(self) -> dict[int, CocoCategory]:
        hidden_key = HiddenFields.CAT_ID_TO_OBJ.value
        if not hasattr(self, hidden_key):
            _map = {cat.id: cat for cat in self.categories}
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def _cat_name_to_obj_map(self) -> dict[str, CocoCategory]:
        hidden_key = HiddenFields.CAT_NAME_TO_OBJ.value
        if not hasattr(self, hidden_key):
            _map = {cat.name: cat for cat in self.categories}
            setattr(self, hidden_key, _map)
        return getattr(self, hidden_key)

    @property
    def iter(self):
        """Accessor to handle iterating Coco fields."""
        if self._iter is None:
            self._iter = CocoIter(self)
        return self._iter

    @property
    def viz(self):
        """Accessor to handle all COCO visualization."""
        if self._viz is None:
            self._viz = CocoViz(self)
        return self._viz

    # internal methods

    def _add_image(self, image: CocoImage):
        self._update_image_maps(image)
        self.images.append(image)
        return image.id

    def _update_image_maps(self, new_image: CocoImage):
        self._image_id_to_obj_map[new_image.id] = new_image
        self._image_path_to_obj_map[new_image.file_name] = new_image
        self._image_id_to_annot_ids_map[new_image.id] = set()

    def _update_annot_maps(self, new_annot: CocoAnnotation):
        self._annot_id_to_obj_map[new_annot.id] = new_annot
        self._image_id_to_annot_ids_map[new_annot.image_id].add(new_annot.id)

    def _update_cat_maps(self, new_cat: CocoCategory):
        self._cat_name_to_obj_map[new_cat.name] = new_cat
        self._cat_id_to_obj_map[new_cat.id] = new_cat

    def _get_next_image_id(self):
        """Get the next available (i.e. unused) Image ID."""
        return max(self._image_id_to_obj_map, default=0) + 1

    def _get_next_annot_id(self):
        """Get the next available (i.e. unused) Annotation ID."""
        return max(self._annot_id_to_obj_map, default=0) + 1

    def _get_next_cat_id(self):
        """Get the next available (i.e. unused) Category ID."""
        return max(self._cat_id_to_obj_map, default=0) + 1

    def add_image(self, image: CocoImage, strict=True):
        """Add a CocoImage to the Dataset.

        Warnings:
            This function should not be used in a loop, as its runtime scales
            with the number of images already in the dataset. Use ``add_images`` instead,
            to add many images.

        Args:
            image (CocoImage): The CocoImage to add
            strict: Flag to perform strict image adding.
                If True, adding an image with an ID that already exists in the dataset will raise a ValueError.
                If False, an image with a repeated ID will be copied and remapped to a new ID that doesn't conflict.

        Returns:
            The ID of the added image
        """
        if image.id in self._image_id_to_obj_map:
            if strict:
                msg = f"Cannot add this image since its ID: {image.id} is already used in the dataset."
                raise ValueError(msg)
            image = copy.deepcopy(image)
            image.id = self._get_next_image_id()

        return self._add_image(image)

    def _add_annotation(self, annotation: CocoAnnotation):
        self.annotations.append(annotation)
        self._update_annot_maps(annotation)
        return annotation.id

    def _add_annotations(self, annotations: Iterable[CocoAnnotation]):
        self.annotations.extend(annotations)
        self._reset_annot_indices()
        return [ann.id for ann in annotations]

    def _add_images(self, images: Iterable[CocoImage]):
        self.images.extend(images)
        self._reset_image_indices()
        return [img.id for img in images]

    def _reset_image_indices(self):
        """Reset all image indices.

        They will be lazily-reconstructed when/if requested later. This is called when the images attribute
        is set to (ala ``coco_dataclass.images = [...]``)
        """
        keys = (
            HiddenFields.IMAGE_ID_TO_OBJ.value,
            HiddenFields.IMAGE_PATH_TO_OBJ.value,
            HiddenFields.IMAGE_ID_TO_ANNOT_IDS.value,
        )
        for map_key in keys:
            if hasattr(self, map_key):
                delattr(self, map_key)

    def _reset_indices(self):
        """Reset all indices.

        If you (as in the developer) don't want to figure out what indices to update,
        just wipe them all. They will be lazily-rebuilt if requested later :)
        """
        self._reset_image_indices()
        self._reset_annot_indices()
        self._reset_category_indices()

    def _reset_annot_indices(self):
        """Reset all annotation indices.

        They will be lazily-reconstructed when/if requested later. This is called when the images attribute
        is set to (ala ``coco_dataclass.images = [...]``)
        """
        keys = (
            HiddenFields.ANNOT_ID_TO_OBJ.value,
            HiddenFields.IMAGE_ID_TO_ANNOT_IDS.value,
        )
        for map_key in keys:
            if hasattr(self, map_key):
                delattr(self, map_key)

    def _reset_category_indices(self):
        keys = (
            HiddenFields.CAT_ID_TO_OBJ.value,
            HiddenFields.CAT_NAME_TO_OBJ.value,
        )
        for map_key in keys:
            if hasattr(self, map_key):
                delattr(self, map_key)

    def validate(
        self,
        *,
        check_images_loadable=False,
        check_image_size=False,
        disable_progress: bool | None = None,
        image_loader: str | type[il.ImageLoader] = "auto",
    ):
        """Validate the current instance for many measures of validity.

        Checks for:
        - Duplicate image IDs, image paths, annot IDs, category IDs, and category names.
        - Exact duplicate annotation bounding boxes in an image.
        - Annotations with <=0 width or height.
        - Annotations possibly being in XYXY format.
        - Annotations with boxes which don't have 4 elements.
        - Annotations that are wholly out of the reported image bounds.
        - [If `check_images_loadable`] Images which cannot be loaded by ``image_loader``.
        - [If `check_image_size`] Images with a different width/height than reported by ``image_loader``.

        Args:
            check_images_loadable: Flag to check if images' can be found and loaded with ``image_loader``.
            check_image_size: Flag to check if images' width/height in the dataset
                match their width/height on disk.
            disable_progress: Forwarded to `tqdm(disable=)` any progress bars.
            image_loader: Which image loader to use if `check_image_size`.

        Raises:
            ValueError: If any check failed.
        """
        msgs = []
        if len(self.images) != len(frozenset(self.iter.image_ids)):
            num_duplicates = len(self.images) - len(frozenset(self.iter.image_ids))
            msgs.append(f"There are {num_duplicates} duplicate Image IDs.")

        if len(self.images) != len(frozenset(self.iter.image_paths)):
            num_duplicates = len(self.images) - len(frozenset(self.iter.image_paths))
            msgs.append(f"There are {num_duplicates} duplicate Image Paths.")

        if len(self.annotations) != len(frozenset(self.iter.annotation_ids)):
            num_duplicates = len(self.annotations) - len(frozenset(self.iter.annotation_ids))
            msgs.append(f"There are {num_duplicates} duplicate Annotation IDs.")

        if len(self.categories) != len(frozenset(self.iter.category_ids)):
            num_duplicates = len(self.categories) - len(frozenset(self.iter.category_ids))
            msgs.append(f"There are {num_duplicates} duplicate Category IDs.")

        if len(self.categories) != len(frozenset(self.iter.category_names)):
            num_duplicates = len(self.categories) - len(frozenset(self.iter.category_names))
            msgs.append(f"There are {num_duplicates} duplicate Category names.")

        # Check for duplicate bounding boxes.
        # Need to do the grouping manually since our internal index may be fricked up.
        bad_ims = {}
        for image_id, annots in groupby(sorted(self.annotations, key=lambda a: a.image_id), key=lambda a: a.image_id):
            anns_in_img = tuple(annots)
            set_of_boxes = frozenset(tuple(ann.bbox) for ann in anns_in_img)
            n_duplicates = len(anns_in_img) - len(set_of_boxes)
            if n_duplicates:
                bad_ims[image_id] = n_duplicates
        if bad_ims:
            msg = (
                f"There are {sum(bad_ims.values())} duplicate bounding boxes across {len(bad_ims)} images."
                f" The affected image IDs are {list(bad_ims)}."
            )
            msgs.append(msg)

        # Check for degenerate bounding boxes
        zero_annots = [i for i, annot in enumerate(self.annotations) if 0 in annot.bbox[2:4]]
        if zero_annots:
            msg = (
                f"{len(zero_annots)}/{len(self.annotations)} annotations have 0 width or height."
                f" They are at the indices {zero_annots}."
            )
            msgs.append(msg)
        neg_wh_annots = [i for i, annot in enumerate(self.annotations) if any(f < 0 for f in annot.bbox[2:4])]
        if neg_wh_annots:
            msg = (
                f"{len(neg_wh_annots)}/{len(self.annotations)} annotations have a negative width or height."
                f" They are at indices {neg_wh_annots}."
            )
            msgs.append(msg)

        # Check if boxes _may_ be in XYXY
        boxes_are_xyxy = all(
            len(annot.bbox) == 4 and annot.bbox[2] > annot.bbox[0] and annot.bbox[3] > annot.bbox[1]
            for annot in self.annotations
        )
        if boxes_are_xyxy and self.annotations:
            # This is a heuristic, so rather than RAISE we will just log the warning.
            msg = "All annotations appear to be in XYXY format. They should be in XYWH."
            logger.warning(msg)

        # Box lengths. We expect all boxes to have length 4.
        box_lengths = Counter(len(annot.bbox) for annot in self.annotations)
        if len(box_lengths) > 1:
            # N.B. If there are no annotations, then len(box_lengths) == 0
            msg = f"Boxes in the dataset have the length distribution: {box_lengths}. They should only have length 4."
            if 5 in box_lengths:
                msg += " Rotated boxes should be stored in the `.bbox_rotated` attribute of annotations."
            msgs.append(msg)
        elif 4 not in box_lengths and self.annotations:
            # That single element should be length 4.
            box_len, _ = box_lengths.popitem()
            msg = f"Boxes stored in the .bbox attribute should be length 4, but they are all length {box_len}."
            if box_len == 5:
                msg += " Rotated bounding boxes should be stored in the `.bbox_rotated` attribute of annotations."
            msgs.append(msg)

        # Check for out-of-bounds images
        #  N.B. As before, make our own map since the internal index could be fricked up.
        images_with_bad_anns = defaultdict(list)
        quick_map = {im.id: im for im in self.images}
        for image_id, anns in groupby(sorted(self.annotations, key=lambda a: a.image_id), key=lambda a: a.image_id):
            try:
                im = quick_map[image_id]
            except KeyError:
                # Fricked up ID - ignore.
                continue
            w, h = im.width, im.height
            if w is None or h is None:
                # Width, height are technically optional fields.
                continue

            for ann in anns:
                if (
                    (ann.bbox[0] > w)  # Off to the right
                    or (ann.bbox[1] > h)  # Off to the bottom
                    or (ann.bbox[0] + ann.bbox[2] < 0)  # Off to the left
                    or (ann.bbox[1] + ann.bbox[3] < 0)  # Off to the top
                ):
                    # This is annotation is wholly out of bounds.
                    images_with_bad_anns[im.id].append(ann.id)

        if images_with_bad_anns:
            all_annotations = [ann_id for ann_list in images_with_bad_anns.values() for ann_id in ann_list]
            msg = (
                f"There are {len(all_annotations)} annotations that were wholly out of bounds,"
                f" belonging to {len(images_with_bad_anns)} images. The affected image IDs are"
                f" {list(images_with_bad_anns)}. The affected annotation IDs are {all_annotations}."
            )
            msgs.append(msg)

        if check_images_loadable and self.images:
            bad_ims = []
            pbar = tqdm(
                self.images,
                disable=disable_progress,
                desc="Checking if images are loadable",
            )
            for im in pbar:
                try:
                    loader = il.get_image_loader(image_loader, file_path=im.file_name)
                except (FileNotFoundError, RuntimeError):
                    # If the image isn't on disk, then we may not find a loader for it in "auto" mode.
                    bad_ims.append(im)
                    continue
                if not loader.can_load_image(im.file_name):
                    bad_ims.append(im)

            if bad_ims:
                invalid_prefixes = frozenset(
                    filter(
                        None,
                        (first_invalid_path_segment(bi.file_name) for bi in bad_ims),
                    )
                )
                any_relative = any(not ip.is_absolute() for ip in invalid_prefixes)
                any_absolute = not any_relative or any(ip.is_absolute() for ip in invalid_prefixes)

                msg = f"{len(bad_ims)}/{len(self.images)} images are not loadable."

                if any_absolute:
                    msg += f" Their first invalid segments are: {sorted(invalid_prefixes)}."
                if any_relative:
                    msg += " At least one image path is relative. Consider making the image paths absolute."
                msgs.append(msg)

        if check_image_size and self.images:
            try:
                _ = self.update_image_shapes(
                    in_place=False,
                    strict=True,
                    progress=not disable_progress,
                    image_loader=image_loader,
                )
            except RuntimeError as e:
                msgs.append(str(e))

        if msgs:
            substr = "is 1 issue" if len(msgs) == 1 else f"are {len(msgs)} issues"
            msg = f"There {substr} with the dataset: \n"
            msg += "\n".join(("- " + m) for m in msgs)
            raise ValueError(msg)

    def _get_instance(self, in_place: bool):
        if in_place:
            return self

        other = copy.deepcopy(self)
        return other

    def update_image_shapes(
        self: tp.Self,
        in_place=False,
        strict=False,
        progress=True,
        *,
        image_loader: str | type[il.ImageLoader] = "auto",
    ) -> tp.Self:
        """Update the shapes of CocoImages based on values read from disk.

        Args:
            in_place: Flag to mutate images in place.
            strict: Flag to raise `RuntimeError` on a difference between a saved value
                and read value.
            progress: Flag to enable TQDM.
            image_loader: Which image_loader to use for computing the new shape. Can be the name of
                an image loader (e.g. "rasterio"), "auto" to infer from the file, or an ImageLoader type.

        Raises:
            RuntimeError: If `strict` and any image has the wrong width/height.
        """
        inst = self._get_instance(in_place)
        if not inst.images:
            return inst

        bad_images = []
        loader = il.get_image_loader(image_loader, file_path=inst.images[0].file_name)
        # progress=True   -> None (disabled for non-TTY)
        # progress=False -> True (disabled always)
        disable_tqdm = not progress or None
        for im in tqdm(inst.images, disable=disable_tqdm, desc="Checking image shapes"):
            real_width, real_height = loader.get_image_shape(im.file_name)
            if (im.width, im.height) != (real_width, real_height):
                bad_images.append((im, real_width, real_height))

        if not bad_images:
            return inst

        msg = (
            f"{len(bad_images)}/{len(self.images)} images had incorrect widths and heights."
            f" The bad images were: {[i[0].id for i in bad_images]}"
        )
        if strict:
            raise RuntimeError(msg)
        # If we aren't in a strict mode, update the images in the instance.
        logger.warning(msg)
        for im, new_width, new_height in bad_images:
            im.width = new_width
            im.height = new_height
        return inst

    def get_category(self, category: CategorySpec, /):
        """Get the CocoCategory associated with the given id or name.

        Args:
            category: The specifier for the category to retrive.
                - (CocoCategory) the instance to yield, if it is in the Dataclass.
                - (int) The ID of the category
                - (str) The name of the category (case sensitive)
                - (complex) The index of the category, as the imaginary component. (e.g., 10j -> categories[10])

        Raises:
            KeyError: If there are no categories matching the provided specification.
        """
        if isinstance(category, complex):
            return self.categories[int(category.imag)]

        if isinstance(category, CocoCategory):
            existing_cat = self._cat_id_to_obj_map[category.id]
            if category == existing_cat:
                # Return the existing category in case the user is going to mutate the returned category.
                return existing_cat
            raise KeyError("The provided CocoCategory is not in this Coco Dataclass.")

        try:
            return self._cat_id_to_obj_map[int(category)]
        except (KeyError, ValueError, TypeError):
            return self._cat_name_to_obj_map[str(category)]

    def add_annotation(self, annotation: CocoAnnotation, strict=True):
        """Attach a CocoAnnotation object to this instance.

        Args:
            annotation: Annotation instance to add.
            strict: Flag to enable strict annotation adding.
                True: Raise a ValueError if an annotation with the provided ID already exists.
                False: Remap new annotations to unused IDs if needed.
        """
        if annotation.id in self._annot_id_to_obj_map:
            if strict:
                msg = f"Cannot add this annotation since its ID: {annotation.id} is already in use."
                raise ValueError(msg)
            annotation = copy.deepcopy(annotation)
            annotation.id = self._get_next_annot_id()

        return self._add_annotation(annotation)

    def add_annotations(self, annotations: Iterable[CocoAnnotation], strict=True):
        """Attach multiple CocoAnnotations to this instance.

        Args:
            annotations: Iterable of CocoAnnotations to attach
            strict: Flag to perform strict annotation adding.
                If True, adding annotations with IDs that already exist in the dataset will raise a ValueError.
                If False, annotations with repeated IDs will be copied and remapped to new, available IDs.

        Returns:
            List of annotation IDs attached.
        """
        annotations = list(annotations)
        intersecting_ids = set(self._annot_id_to_obj_map).intersection(a.id for a in annotations)

        if intersecting_ids:
            if strict:
                msg = f"The following ids were conflicting: {intersecting_ids}. Set `strict=False` to remap these IDs."
                raise ValueError(msg)
        else:
            # No intersecting IDs. Easy way:
            return self._add_annotations(annotations)

        # There were intersections. Defer the intersection to the individual method.
        return [self.add_annotation(ann, strict=False) for ann in annotations]

    def add_images(self, images: Iterable[CocoImage], strict=True):
        """Attach multiple CocoImages to this instance.

        Args:
            images: An iterable of CocoImages to attach
            strict: Flag to perform strict image adding.
                If True, adding images with IDs that already exist in the dataset will raise a ValueError.
                If False, images with repeated IDs will be copied and remapped to new IDs that don't conflict.

        Returns:
            List of added image IDs
        """
        images = list(images)
        intersecting_ids = {img.id for img in self.images}.intersection(img.id for img in images)
        if intersecting_ids:
            if strict:
                msg = (
                    f"The following ids were conflicting: {intersecting_ids}. Set `strict=False` to automatically "
                    f"remap these IDs. "
                )
                raise ValueError(msg)
        else:
            # No intersecting IDs, so do it the easy way.
            return self._add_images(images)

        # There were intersecting IDs, so we have to do things the hard way.
        return [self.add_image(img, strict=strict) for img in images]

    def random_split(self: tp.Self, proportions: Sequence[float | int], seed=None) -> list[tp.Self]:
        """Splits a coco dataset into partitions with random selection without replacement.

        Args:
            proportions: Percentages of total images or ratios to split the dataset into.

                Can provide proportions as percentages.
                    ex: proportions=[0.7, 0.2, 0.1] -> Returns 70%, 20%, and 10% of the dataset
                Can provide proportions as ratios.
                    ex: proportions=[1, 2] -> Equivalent to [0.33, 0.67]
                Can provide proportions that equate to a subset of the entire dataset.
                    ex: proportions=[0.1, 0.1, 0.1] -> Returns 30% of the dataset split equally
                Providing one proportion assumes you would like the rest of the dataset as the other proportion.
                    ex: proportions=[0.9] -> Returns 2 partitions, 90% and 10% of the entire dataset.
            seed: Random seed.

        Returns:
            ds_partitions: List of coco dataset partitions.
        """
        if any(p <= 0 for p in proportions):
            raise ValueError("Proportions cannot be 0 or negative.")

        ds = self
        if round(sum(proportions), 2) < 1:
            if len(proportions) == 1:
                # use the given proportion and the remaining proportion to create partitions
                proportions = [proportions[0], 1 - proportions[0]]
            else:
                # if not partitioning the whole dataset, sample the requested subset size to partition.
                ds = self.sample(amount=sum(proportions), seed=seed)

        if len(proportions) > len(ds.images):
            msg = (
                f"The given number of partitions: {len(proportions)} is greater than the number of images: "
                f"{len(ds.images)}. Every partition will not get at least one image."
            )
            raise ValueError(msg)

        # Normalize to percentages if not already
        proportions = [x / sum(proportions) for x in proportions]

        total_images = len(ds.images)
        partitions = [x * total_images for x in proportions]  # get number of images for each partition
        partition_total = sum(int(x) for x in partitions)  # get the number of whole images used for partitions
        remaining = total_images - partition_total

        # Distribute from remaining images starting at smallest partition, use all remaining images
        while remaining:
            partitions[np.argmin(partitions)] += 1
            remaining -= 1

        # Distribute between partitions if there are still partitions with no images
        for part in partitions:
            # find partition with no images
            if part < 1:
                # take one image from the largest partition and give to the empty partition
                partitions[partitions.index(part)] += 1
                partitions[np.argmax(partitions)] -= 1

        # Get list of shuffled image ids
        rng = np.random.default_rng(seed)
        shuffled_img_ids = rng.permutation([img.id for img in ds.images]).tolist()

        # Get indices for random_id list
        total = 0
        partition_indices = [0]
        for part in partitions:
            total += int(part)
            partition_indices.append(total)

        # Create coco objs from partitions of shuffled_img_ids
        ds_partitions = []
        for _i, (begin, end) in enumerate(pairwise(partition_indices)):
            # get section of random indices to create new ds with
            img_ids = shuffled_img_ids[begin:end]
            ds = self.slice(images=img_ids)
            ds_partitions.append(ds)

        return ds_partitions

    def get_image(self, image_spec: ImageSpec, /):
        """Retrieve an image object.

        Args:
            image_spec: Must be one of:
                - (CocoImage) A `CocoImage` instance in this dataset.
                - (int) The ID of a `CocoImage`
                - (complex) A shortcut to get an image by its index. i.e., 10j -> images[10].
                - (PathLike) The path to an image.

        Raises:
            ValueError: If ``image_spec`` is `None`.
            KeyError: If there are no images matching the provided arguments.
        """
        if isinstance(image_spec, complex):
            # Shortcut to use as index of image
            idx = int(image_spec.imag)
            return self.images[idx]

        if isinstance(image_spec, CocoImage):
            existing_img = self._image_id_to_obj_map[image_spec.id]
            if existing_img == image_spec:
                # Return the existing image in case the user is going to mutate the returned category.
                return existing_img
            raise KeyError("The provided CocoImage is not in this Coco Dataclass.")

        try:
            return self._image_id_to_obj_map[int(image_spec)]
        except (ValueError, KeyError, TypeError):
            return self._image_path_to_obj_map[str(image_spec)]

    # Disable PYI041 (redundant-numeric-union) for clarity to user.
    def get_annotation(self, annot_spec: int | complex, /):  # noqa: PYI041
        """Retrieve an annotation by its ID or index.

        Args:
            annot_spec: ID of the annotation to retrieve, if int. If a complex number, then the annotation's index
                as the imaginary part (e.g., 10j -> annotations[10])
        """
        if isinstance(annot_spec, complex):
            return self.annotations[int(annot_spec.imag)]

        return self._annot_id_to_obj_map[annot_spec]

    def add_category(self, category: CocoCategory, strict=True):
        """Attach a CocoCategory to this instance.

        Args:
            category: Category to attach to this dataset.
            strict: Flag to perform strict category adding.
                If True, adding a category with an ID that already exists in the dataset will raise a ValueError.
                If False, a category with a repeated ID will be copied and remapped to a new ID that doesn't conflict.

        Returns:
            The ID of the added category.

        Raises:
            ValueError:
                If strict=True and a category with the provided ID already exists; or
                If a category with the provided name already exists.
        """
        if category.id in self._cat_id_to_obj_map:
            if strict:
                msg = f"Cannot add this category since its ID: {category.id} is already in use."
                raise ValueError(msg)
            category = copy.deepcopy(category)
            category.id = self._get_next_cat_id()

        self._update_cat_maps(category)
        self.categories.append(category)
        return category.id

    def add_categories(self, categories: Iterable[CocoCategory], strict=True):
        """Attach multiple CocoCategories to this instance.

        Args:
            categories: One or more CocoCategories to attach
            strict: Flag to perform strict category adding.
                If True, adding one or more categories with a conflicting ID will raise a ValueError.
                If False, categories will have their ID remapped, if needed.

        Returns:
            IDs of all the added categories
        """
        categories = list(categories)
        intersecting_ids = set(self._cat_id_to_obj_map).intersection(c.id for c in categories)

        if intersecting_ids and strict:
            msg = f"The following IDs were already used: {intersecting_ids}. Set `strict=False` to remap the IDs."
            raise ValueError(msg)

        return [self.add_category(c, strict=strict) for c in categories]

    def get_annotations_by_image(self, image: ImageSpec):
        """Get all the COCO annotations associated with the given image.

        Args:
            image: ID or filepath to image of interest.

        Returns:
            The list of CocoAnnotations for the given image.
        """
        img_id = self.get_image(image).id
        annot_ids = self._image_id_to_annot_ids_map[img_id]
        return [self._annot_id_to_obj_map[i] for i in annot_ids]

    @tp.overload
    def remove_slice(
        self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        in_place: bool = ...,
        return_remainder: tp.Literal[False] = ...,
        annotation_ids: Iterable[int] | None = None,
    ) -> tp.Self: ...

    @tp.overload
    def remove_slice(
        self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        in_place: bool = ...,
        return_remainder: tp.Literal[True] = ...,
        annotation_ids: Iterable[int] | None = None,
    ) -> tuple[tp.Self, tp.Self]: ...

    def remove_slice(
        self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        in_place=False,
        return_remainder=False,
        annotation_ids: Iterable[int] | None = None,
    ) -> tp.Self | tuple[tp.Self, tp.Self]:
        """Return a dataset with specified entries removed.

        Notes:
            When an image or category is removed, all annotations associated with that image or category
            will also be removed.

            Depending on the input arguments, there could be empty images or categories in the
            returned dataset. These can be manually pruned using `compress()`.

        Args:
            images: Iterable of images to remove, using any supported specifier (int, complex, PathLike, CocoImage)
            annotations: Iterable of annotation to remove, using any supported specifier (int, complex)
            categories: Iterable of categories to remove, using any supported specifier (int, complex, str)
            in_place: Flag to perform the operation in place.
            return_remainder: Flag to return a dataset consisting of all the removed elements.
                This consists of the removed annotations and their containing images/categories.
            annotation_ids: [DEPRECATED] Use ``annotations`` instead.

        Returns:
            A dataset with the specified elements removed.
        """
        categories = tuple(categories)
        images = tuple(images)
        annotations = frozenset(annotations)

        if annotation_ids is not None:
            msg = "`annotation_ids` was renamed to `annotations`."
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            annotations = annotations.union(annotation_ids)
        del annotation_ids

        if all(not a for a in (images, annotations, categories)):
            # We are removing nothing
            logger.warning("Coco.remove_slice called without any arguments. Nothing will be removed.")

        # N.B. Still copy even if we are removing nothing, since the user may further mutate the returned
        #  object.
        me = self._get_instance(in_place)

        # Masks with entries to remove.
        image_mask = np.zeros(len(me.images), dtype=bool)
        annotation_mask = np.zeros(len(me.annotations), dtype=bool)
        category_mask = np.zeros(len(me.categories), dtype=bool)

        # Note the things we need to remove, starting with "upstream" entries.
        if categories and me.categories:
            category_filter_ids = frozenset(me.get_category(spec).id for spec in categories)
            category_mask |= [c.id in category_filter_ids for c in me.categories]
            if me.annotations:
                annotation_mask |= [a.category_id in category_filter_ids for a in me.annotations]

        if images and me.images:
            image_filter_ids = frozenset(me.get_image(spec).id for spec in images)
            image_mask |= [i.id in image_filter_ids for i in me.images]
            if me.annotations:
                annotation_mask |= [a.image_id in image_filter_ids for a in me.annotations]

        if annotations and me.annotations:
            annotation_filter_ids = frozenset(me.get_annotation(spec).id for spec in annotations)
            annotation_mask |= [a.id in annotation_filter_ids for a in me.annotations]

        if not return_remainder:
            # If we don't remove any entries, no need to remake the relevant list
            if any(image_mask):
                me.images = list(compress(me.images, ~image_mask))
            if any(category_mask):
                me.categories = list(compress(me.categories, ~category_mask))
            if any(annotation_mask):
                me.annotations = list(compress(me.annotations, ~annotation_mask))
            return me

        # Base the return set on the removed annotations
        other_annots = list(map(copy.deepcopy, compress(me.annotations, annotation_mask)))
        image_ids = frozenset(a.image_id for a in other_annots)
        cat_ids = frozenset(a.category_id for a in other_annots)
        images = [copy.deepcopy(im) for im in me.images if im.id in image_ids]
        cats = [copy.deepcopy(c) for c in me.categories if c.id in cat_ids]

        remainder_ds = copy.deepcopy(me)
        remainder_ds.annotations = other_annots
        remainder_ds.categories = cats
        remainder_ds.images = images

        if any(image_mask):
            me.images = list(compress(me.images, ~image_mask))
        if any(category_mask):
            me.categories = list(compress(me.categories, ~category_mask))
        if any(annotation_mask):
            me.annotations = list(compress(me.annotations, ~annotation_mask))
        return me, remainder_ds

    @tp.overload
    def slice(
        self: tp.Self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        return_remainder: tp.Literal[False] = ...,
        copy_entities=True,
        annotation_ids: Iterable[int] | None = None,
    ) -> tp.Self: ...

    @tp.overload
    def slice(
        self: tp.Self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        return_remainder: tp.Literal[True] = ...,
        copy_entities=True,
        annotation_ids: Iterable[int] | None = None,
    ) -> tuple[tp.Self, tp.Self]: ...

    def slice(
        self: tp.Self,
        *,
        images: Iterable[ImageSpec] = (),
        annotations: Iterable[int | complex] = (),
        categories: Iterable[CategorySpec] = (),
        return_remainder=False,
        copy_entities=True,
        annotation_ids: Iterable[int] | None = None,
    ) -> tp.Self | tuple[tp.Self, tp.Self]:
        """Create a new Coco dataset with a subset of this dataset's entries.

        Users should provide one or more of {``images``, ``annotation_ids``, ``categories``}.
        Entities matching these criteria will be extracted into a new dataset object. If more than
        one set of specifiers are provided, entities are extracted if they match all specifiers provided (if relevant).

        The sliced set may have images w/o annotations. If you want to avoid this,
        call ``self.compress()`` on the returned object. If ``return_remainder``, the "remainder" dataset
        is necessarily compressed by manner of its construction.

        By default, the sliced dataset will include all categories as ``self``. The sliced dataset will contain fewer
        categories if ``categories`` is provided.

        Notes:
            If your focus is to remove rather than keep certain elements, consider using ``.remove_slice()``

        Args:
            images: Iterable of images to select.
            annotations: Iterable of annotations to select.
            categories: Iterable of categories to select.
            return_remainder: Flag to return a dataset with all the entities _not_ sliced as a
                second element. This dataset is always compressed (i.e., it will not contain "empty"
                images).
            copy_entities: If the entities should be copied into the return datasets. On is safer,
                but can slow the operation if you aren't going to mutate the entities in the returned
                datasets (e.g., if you are only going to persist the sliced data to disk).
            annotation_ids: [DEPRECATED] use ``annotations``.

        Returns:
            The sliced dataset. If ``return_remainder``, the tuple (sliced_dataset, all_other_data)
        """
        # TODO: Add support for OR combination of desired properties
        categories = tuple(categories)
        images = tuple(images)
        annotations = frozenset(annotations)

        if annotation_ids is not None:
            msg = "`annotation_ids` was renamed to `annotations`."
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            annotations = annotations.union(annotation_ids)
        del annotation_ids

        image_mask = np.ones(len(self.images), dtype=bool)
        annotation_mask = np.ones(len(self.annotations), dtype=bool)
        category_mask = np.ones(len(self.categories), dtype=bool)

        if all(not a for a in (images, annotations, categories)):
            logger.warning("Coco.slice called with no values. Returning an instance with no images/annotations.")
            image_mask = ~image_mask
            annotation_mask = ~annotation_mask

        if images and self.images:
            image_filter_ids = frozenset(self.get_image(spec).id for spec in images)
            image_mask &= [i.id in image_filter_ids for i in self.images]
            if self.annotations:
                annotation_mask &= [a.image_id in image_filter_ids for a in self.annotations]

        if annotations and self.annotations:
            annotation_filter_ids = frozenset(self.get_annotation(spec).id for spec in annotations)
            annotation_mask &= [a.id in annotation_filter_ids for a in self.annotations]

        if categories and self.categories:
            category_filter_ids = frozenset(self.get_category(spec).id for spec in categories)
            category_mask &= [c.id in category_filter_ids for c in self.categories]
            if self.annotations:
                annotation_mask &= [a.category_id in category_filter_ids for a in self.annotations]

        # Make the new return object
        new_ds = self.__class__()  # N.B. Use this wonky thing since we might be in a child class!
        # N.B. Wonkiness begets more wonkiness.

        if copy_entities:
            new_ds.info = copy.deepcopy(self.info)
            new_ds.licenses = copy.deepcopy(self.licenses)
            new_ds.add_images(map(copy.deepcopy, compress(self.images, image_mask)))
            new_ds.add_categories(map(copy.deepcopy, compress(self.categories, category_mask)))
            new_ds.add_annotations(map(copy.deepcopy, compress(self.annotations, annotation_mask)))
            new_ds.update_extra_fields(copy.deepcopy(self.get_extra_fields()))
        else:
            new_ds.info = self.info
            new_ds.licenses = self.licenses
            new_ds.add_images(compress(self.images, image_mask))
            new_ds.add_categories(compress(self.categories, category_mask))
            new_ds.add_annotations(compress(self.annotations, annotation_mask))
            new_ds.update_extra_fields(self.get_extra_fields())

        if not return_remainder:
            return new_ds  # Done

        # TODO: Eliminate constraint that the inverse is necessarily compressed.
        #  We will base the inverse set on the inverse of the annotation_mask.
        #  Then, we will add all the images we need from self to support those annotations.
        other_annots = list(compress(self.annotations, ~annotation_mask))
        image_ids = frozenset(a.image_id for a in other_annots)
        category_ids = frozenset(a.category_id for a in other_annots)
        images = (i for i in self.images if i.id in image_ids)
        categories = (i for i in self.categories if i.id in category_ids)
        remainder_ds = self.__class__()

        if copy_entities:
            remainder_ds.info = copy.deepcopy(self.info)
            remainder_ds.licenses = copy.deepcopy(self.licenses)
            remainder_ds.add_images(map(copy.deepcopy, images))
            remainder_ds.add_categories(map(copy.deepcopy, categories))
            remainder_ds.add_annotations(map(copy.deepcopy, other_annots))
            remainder_ds.update_extra_fields(copy.deepcopy(self.get_extra_fields()))
        else:
            remainder_ds.info = self.info
            remainder_ds.licenses = self.licenses
            remainder_ds.add_images(images)
            remainder_ds.add_categories(categories)
            remainder_ds.add_annotations(other_annots)
            remainder_ds.update_extra_fields(self.get_extra_fields())

        return new_ds, remainder_ds

    def __setattr__(self, key, value):
        """Hook to reset internal indices when certain properties are assigned to."""
        if key == "images":
            self._reset_image_indices()
        elif key == "annotations":
            self._reset_annot_indices()
        elif key == "categories":
            self._reset_category_indices()
        return super().__setattr__(key, value)

    def __repr__(self):
        """Express a useful representation for debugging purposes only.

        This representation is not useful for creating an instance of this class.
        """
        num_images = len(self.images)
        num_categories = len(self.categories)
        num_annots = len(self.annotations)
        return f"<{self.__class__.__name__} {num_images=} {num_categories=} {num_annots=}>"

    @classmethod
    def __default_key_remapping__(cls) -> dict[str, str] | None:
        """Test."""
        return COMMON_COCO_PATH_CORRECTIONS

    def __pre_to_dict__(self: tp.Self, **kwargs) -> tp.Self:
        """Hook to modify the dataclass instance before to_dict is invoked."""
        try:
            self.validate()
        except ValueError as e:
            msg = "Validation failed. The exported dataset is degenerate in one or more ways:\n%s"
            logger.warning(msg, str(e))
        return self

    def __post_to_dict__(self, dikt: dict, **kwargs) -> dict:
        """Hook to modify the dataclass instance after to_dict is invoked but before it's returned."""
        info_dict: dict = dikt["info"]
        old_date = info_dict["date_created"]
        old_year = info_dict.get("year")
        info_dict["date_created"] = datetime.now(UTC).isoformat()
        info_dict["year"] = str(datetime.now().year)

        # Handle the case where `dikt["info"]["metadata"] is None.
        metadata_dict = info_dict.get("metadata") or {}
        metadata_dict["old_date"] = old_date
        metadata_dict["old_year"] = old_year
        info_dict["metadata"] = metadata_dict
        return dikt

    def __post_from_dict__(self, dikt: dict):
        """Hook to call side effects upon creating a dataclass instance from a dictionary.

        The hook may modify the dataclass instance. It should not return anything.
        The hook receives the input dictionary as an argument.

        """
        try:
            self.validate()
        except ValueError as e:
            msg = "Validation failed. The imported dataset is degenerate in one or more ways:\n%s"
            logger.warning(msg, str(e))

    def __post_init__(self):
        """Called automatically after __init__()."""
        self._rand = None
        self._iter = None
        self._viz = None
        self._shutil = None
        self._association = None

        if isinstance(self.info, list | tuple) and len(self.info) == 1:
            # Some JSON files have the info object erroneously in a list
            self.info = self.info[0]

    __str__ = __repr__
