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
"""A module of classes used to load images as `PIL.Image.Image` or `numpy.ndarray` instances using various backends.

Each ImageLoader provides a uniform interface for different image-loading backends, such as Pillow.
To get a loader object, use `il.get_image_loader()`. For one-off loading, `il.load_image()` or
`il.load_image_as_numpy()` are suggested. The one-off methods will try to use more specific methods
before falling back to more generic ones (like `pil` and `cv2`.)

If the same backend should be used for multiple images, getting the backend once and re-using it is for each
image is significantly faster than using the one-off methods in a loop. Additionally, if you need to load multiple
windowed-regions from a single image, using the `yield_windows` method at the backend-level
(e.g. `PILLoader.yield_windows`) or the module-level (i.e., `il.yield_windows`) is SIGNIFICANTLY faster since file
handles and internal objects can be re-used.

Image loading behavior (e.g. backends to try or methods for handling complex imagery) can be customized
globally or in a context using the `configure()` or `config_context()` functions, respectively.

Example::
    import colt.image_loaders as il

    img_path = "path/to/image.nitf"
    loader = il.get_image_loader_for_file_path(img_path)
    pil_image = loader.load_image(img_path, window=(0, 0, 500, 500))
    np_array = loader.load_image_as_numpy(img_path, window=(0, 0, 500, 500))
    # np.ndarrays are always in (H, W, C)

    # Load many windows from a single image:
    windows = [(0, 0, 500, 500), (400, 0, 500, 500), (800, 0, 500, 500)]
    for chip in il.yield_windows(img_path, windows=windows, out_type="np"):
        assert isinstance(chip, np.ndarray)
        assert chip.shape[:2] == (500, 500)

    for chip in il.yield_windows(img_path, windows=windows, out_type="pil"):
        assert isinstance(chip, PIL.Image.Image)

When using automatic loader selection, the following loaders are tried in this order:

1. pil (Pillow)
2. rasterio
"""

import contextlib
import warnings

import numpy as np
import numpy.typing as npt
import rasterio
import rasterio.errors
import typing_extensions as tp
from PIL import Image
from rasterio.io import DatasetReader
from rasterio.plot import reshape_as_image
from rasterio.windows import Window

from .misc import PathLike, first_invalid_path_segment

__all__ = (
    "IMAGE_LOADERS",
    "ImageLoader",
    "get_image_loader",
    "get_image_loader_for_file_path",
    "load_image",
    "load_image_as_numpy",
    "yield_windows",
    "PILLoader",
    "RasterioLoader",
)


WindowType = None | tp.Sequence[float]
ResampleType = None | float | tp.Sequence[float]
OutShapeType = None | int | tp.Sequence[int]


def _check_runs(func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except Exception:
        return False
    return True


class ImageLoader:
    """A base class for stateless image loaders.

    Subclasses can be used to load images as `PIL.Image.Image` or `numpy.ndarray` objects with support for
    windowed-reads and efficient-as-possible image size querying.

    Notes:
        Users can get an appropriate concrete loader using ``ImageLoader.get_loader(path)`` or
        ``get_image_loader_for_file_path(path)``.
    """

    @classmethod
    def __init_subclass__(cls, **kwargs):
        """Ensure needed functions exist in subclass.

        Check to ensure that subclass has at least one of the following methods:
            load, load_as_numpy.
        """
        super().__init_subclass__(**kwargs)
        # Since we provide defaults for `load` and `load_as_numpy` that just call each other,
        #  we need to verify that subclasses override at least one of the two methods.

        def _same_code(meth):
            return getattr(cls, meth).__code__.co_code == getattr(ImageLoader, meth).__code__.co_code

        if _same_code("load") and _same_code("load_as_numpy"):
            msg = "At least one of `load(...)` and `load_as_numpy(...)` must be overridden."
            raise TypeError(msg)

    @classmethod
    def is_supported(cls) -> bool:
        """Checks if this ImageLoader is supported in the current environment.

        This will usually be true if all dependencies are installed.
        """
        return True

    @classmethod
    def get_loaders(cls):
        """Return the names of the available images loaders.

        You can also import and print `IMAGE_LOADERS`
        """
        return list(IMAGE_LOADERS)

    @classmethod
    def can_load_image(cls, path: PathLike):
        """Checks if the image at ``path`` can be loaded by this ImageLoader.

        This method attempts to do as little work as necessary, but it may fall back to loading the image into memory.
        """
        return _check_runs(cls.load, path)

    @classmethod
    def get_image_shape(cls, file_path: PathLike):
        """Get an image's shape as the tuple (width, height).

        This method attempts to do as little work as necessary, but it may fall back to loading the image into memory.
        """
        return cls.load(file_path).size

    @staticmethod
    def _validate_args(
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
    ) -> None:
        """Helper to validate the arguments to the image loader. Note this doesn't validate resampling/scaling.

        It checks:
            * That at most one of out_shape and resample_factor are provided
            * That resample factor is len(2) or None
            * That out_shape is len(2) or None
            * That window is len(4) or None.
        """
        if out_shape is not None and resample_factor is not None:
            raise ValueError("Cannot specify both out_shape and resample_factor.")
        if resample_factor is not None and len(resample_factor) != 2:
            raise ValueError(f"{resample_factor=} must be a tuple of (width, height).")
        if out_shape is not None and len(out_shape) != 2:
            raise ValueError(f"{out_shape=} must be a tuple of (width, height).")

        if window is not None and not (
            isinstance(window, tp.Iterable) and isinstance(window, tp.Sized) and len(window) == 4
        ):
            raise ValueError(f"{window} must be a iterable of (x, y, width, height).")

    @staticmethod
    def _construct_args(
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
    ):
        """Standardize arguments into canonical forms.

        Returns:
            The tuple (window, out_shape, resample_factor)
                * window is (x, y, w, h) or None
                * out_shape is (w, h) or None
                * resample_factor is (width factor, height factor) or None
        """
        if window is not None and len(window) == 2:
            window = (0, 0, window[0], window[1])

        if out_shape is not None and not isinstance(out_shape, tp.Sequence):
            if not isinstance(out_shape, int):
                raise ValueError("Non-sequence out_shapes must be of type int")
            out_shape = out_shape, out_shape

        if resample_factor is not None and not isinstance(resample_factor, tp.Sequence):
            if not isinstance(resample_factor, int | float):
                raise ValueError("Non-sequence resample_factor must be of type int or float")
            resample_factor = resample_factor, resample_factor

        return window, out_shape, resample_factor

    @staticmethod
    def _compute_out_shape(
        scale: tp.Sequence[float] | float | None,
        source_shape: tp.Sequence[int],
        window: WindowType = None,
    ) -> tp.Sequence[int] | None:
        """Compute the desired output shape given the arguments.

        Args:
            scale (Sequence[float] | float | None]): Desired resample factor or None.
            source_shape (Sequence[int]): Shape of the input image as (w, h).
            window (WindowType, optional): The window to read as (x, y, w, h) or None.

        Returns:
            (output_width, output_height) or None.
        """
        # Return None. This will specify outshape as `None` and will result in using the provided shape.
        if scale is None:
            return None

        # If the user provided a single scalar, use it for both dimensions.
        w_scale, h_scale = scale if isinstance(scale, tp.Sequence) else (scale, scale)

        # If the user provided a window, use that to compute the shape. Otherwise, use the dataset shape.
        w, h = source_shape if window is None else window[-2:]

        return int(w * w_scale), int(h * h_scale)

    @classmethod
    def _parse_out_type(cls: type[tp.Self], out_type: str = "np"):
        if out_type.lower() == "np":
            return cls.load_as_numpy

        if out_type.lower() == "pil":
            return cls.load

        msg = f"Unrecognized {out_type=}. Must be one of ('pil', 'np')."
        raise ValueError(msg)

    @classmethod
    def load(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
    ) -> Image.Image:
        """Load the image at ``file_path``, and (optionally) extract the chip at ``window``, as a `PIL.Image.Image`.

        Args:
            file_path: Path to the image file.
            window: Optional bounding box to extract from the image as the tuple
                (top-left x, top-left y, width, height). Some loaders may be able to load this region
                into memory without loading the entire image from disk.
            out_shape: Optional (width, height) to use for the output image. If not provided, the image will be loaded
                at its native resolution. Mutually exclusive with resample_factor.
            resample_factor: Optional resampling factor to use for the output image. If not provided, the
                image will be loaded at its native resolution. Mutually exclusive with out_shape.
        """
        arr = cls.load_as_numpy(file_path, window, out_shape, resample_factor)
        if np.issubdtype(arr.dtype, np.complexfloating):
            msg = "Cannot convert complex array to PIL. Complex images not supported"
            raise RuntimeError(msg)

        return Image.fromarray(arr.squeeze()).convert("RGB")

    @classmethod
    def load_as_numpy(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
    ):
        """Load the image as an `np.ndarray` of shape (rows/height, columns/width, channels).

        Args:
            file_path: Path to the image file.
            window: Optional bounding box to extract from the image as the tuple
                (top-left x, top-left y, width, height). Some loaders may be able to load this region
                into memory without loading the entire image from disk.
            out_shape: Optional (width, height) to use for the output image. If not provided, the image will be loaded
                at its native resolution. Mutually exclusive with resample_factor.
            resample_factor: Optional resampling factor to use for the output image. If not provided, the
                image will be loaded at its native resolution. Mutually exclusive with out_shape.
        """
        return np.array(cls.load(file_path, window, out_shape, resample_factor))

    @tp.overload
    @classmethod
    def yield_windows(cls, file_path: PathLike, windows: tp.Iterable[WindowType]) -> tp.Generator[npt.NDArray]: ...

    @tp.overload
    @classmethod
    def yield_windows(
        cls, file_path: PathLike, windows: tp.Iterable[WindowType], out_type: tp.Literal["np"]
    ) -> tp.Generator[npt.NDArray]: ...

    @tp.overload
    @classmethod
    def yield_windows(
        cls, file_path: PathLike, windows: tp.Iterable[WindowType], out_type: tp.Literal["pil"]
    ) -> tp.Generator[Image.Image]: ...

    @tp.overload
    @classmethod
    def yield_windows(
        cls, file_path: PathLike, windows: tp.Iterable[WindowType], out_type: tp.Literal["np", "pil"] = ...
    ) -> tp.Generator[Image.Image] | tp.Generator[npt.NDArray]: ...

    @classmethod
    def yield_windows(
        cls, file_path: PathLike, windows: tp.Iterable[WindowType], out_type: tp.Literal["np", "pil"] = "np"
    ):
        """Yield one or more windows from a given image as PIL Images or numpy arrays.

        Args:
            file_path: Path to the image file.
            windows: A sequence of bounding boxes to extract from the image, each in XYWH format.
            out_type: One of ("pil") or ("np"), defining which output format to use for windows.

        Yields:
            `np.ndarrays` of shape (rows/height, columns/width, channels).
        """
        method = cls._parse_out_type(out_type)

        for window in windows:
            yield method(file_path, window=window)

    @staticmethod
    def get_loader(file_path: PathLike) -> "type[ImageLoader]":
        """Get an appropriate ImagerLoader for the given file."""
        return get_image_loader_for_file_path(file_path)


@contextlib.contextmanager
def _pil_manager(fp: PathLike):
    with open(fp, "rb") as f:
        yield Image.open(f)


class PILLoader(ImageLoader):
    """An ImageLoader which using PIL/Pillow as the backend."""

    @staticmethod
    def _get_image_context(file_path: PathLike, image: Image.Image | None = None):
        if image is None:
            return _pil_manager(file_path)

        return contextlib.nullcontext(image)

    @classmethod
    @tp.override
    def load(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
        *,
        _image: Image.Image | None = None,
    ) -> Image.Image:
        window, out_shape, resample_factor = cls._construct_args(window, out_shape, resample_factor)
        cls._validate_args(window=window, out_shape=out_shape, resample_factor=resample_factor)

        with cls._get_image_context(file_path, _image) as img:
            out_shape = out_shape or cls._compute_out_shape(scale=resample_factor, window=window, source_shape=img.size)

            out_img = img  # Don't overwrite the `img` variable.
            if out_shape is not None:
                out_img = out_img.resize(out_shape, box=window)
            elif window is not None:
                x, y, w, h = window
                out_img = out_img.crop((x, y, x + w, y + h))
            return out_img.convert("RGB")

    @classmethod
    @tp.override
    def load_as_numpy(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
        *,
        _image: Image.Image | None = None,
    ):
        return np.array(cls.load(file_path, window, out_shape, resample_factor, _image=_image))

    @classmethod
    @tp.override
    def yield_windows(
        cls,
        file_path: PathLike,
        windows: tp.Iterable[WindowType],
        out_type: tp.Literal["np", "pil"] = "np",
        *,
        _image: Image.Image | None = None,
    ):
        method = cls._parse_out_type(out_type)

        with cls._get_image_context(file_path, _image) as img:
            for window in windows:
                yield method(file_path, window, _image=img)

    @classmethod
    @tp.override
    def can_load_image(cls, path: PathLike):
        def try_load():
            with _pil_manager(path) as _img:
                pass

        return _check_runs(try_load)

    @classmethod
    @tp.override
    def get_image_shape(cls, file_path: PathLike):
        with open(file_path, "rb") as f:
            return Image.open(f).size


def _get_rasterio_reader_context(fp: PathLike, reader: DatasetReader | None = None):
    if reader is None:
        warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
        return rasterio.open(str(fp), "r")

    return contextlib.nullcontext(reader)


class RasterioLoader(ImageLoader):
    """An ImageLoader which uses the ``rasterio`` library.

    Rasterio can perform efficient windowed reads, and is therefore suited for portions of large images.
    """

    @classmethod
    def is_supported(cls):
        """Checks if this kind of ImageLoader is supported in the current environment."""
        return True

    @classmethod
    @tp.override
    def can_load_image(cls, path):
        def try_load():
            with _get_rasterio_reader_context(path) as _:
                pass

        return _check_runs(try_load)

    @classmethod
    @tp.override
    def get_image_shape(cls, file_path):
        with _get_rasterio_reader_context(file_path) as ds:
            return ds.width, ds.height

    @classmethod
    @tp.override
    def load(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
        *,
        _reader: DatasetReader | None = None,
    ) -> Image.Image:
        arr = cls.load_as_numpy(file_path, window, out_shape, resample_factor, _reader=_reader)
        if np.issubdtype(arr.dtype, np.complexfloating):
            msg = "Cannot convert complex array to PIL."
            raise RuntimeError(msg)

        return Image.fromarray(arr.squeeze()).convert("RGB")

    @classmethod
    @tp.override
    def load_as_numpy(
        cls,
        file_path: PathLike,
        window: WindowType = None,
        out_shape: OutShapeType = None,
        resample_factor: ResampleType = None,
        *,
        _reader: DatasetReader | None = None,
    ):
        window, out_shape, resample_factor = cls._construct_args(window, out_shape, resample_factor)
        cls._validate_args(window=window, out_shape=out_shape, resample_factor=resample_factor)

        with _get_rasterio_reader_context(file_path, _reader) as ds:
            out_shape = out_shape or cls._compute_out_shape(
                scale=resample_factor, window=window, source_shape=(ds.width, ds.height)
            )
            if isinstance(out_shape, tp.Sequence):
                w, h = out_shape
                out_shape = ds.count, h, w

            _window = None if window is None else Window(*window)
            raster = ds.read(window=_window, out_shape=out_shape)

        if raster.ndim == 2:
            # We may have removed the channel dimension above. If so, add it back.
            return raster[..., None]

        # CHW -> HWC
        assert raster.ndim == 3
        return reshape_as_image(raster)

    @classmethod
    @tp.override
    def yield_windows(
        cls,
        file_path: PathLike,
        windows: tp.Iterable[WindowType],
        out_type: tp.Literal["pil", "np"] = "np",
        *,
        _reader: DatasetReader | None = None,
    ):
        method = cls._parse_out_type(out_type)
        with _get_rasterio_reader_context(file_path, _reader) as ds:
            for window in windows:
                yield method(file_path, window=window, _reader=ds)


IMAGE_LOADERS: tp.Mapping[str, type[ImageLoader]] = {
    "rasterio": RasterioLoader,
    "pil": PILLoader,
}


def get_image_loader_for_file_path(file_path: PathLike) -> type[ImageLoader]:
    """Get an appropriate image loader for the given file.

    Args:
        file_path: Path to the image for which a loader is needed.

    Raises:
        FileNotFoundError: If no known loader could open the file, AND the file at ``file_path`` does not exist.
        RuntimeError: If no known loader was able to open the image.
    """
    for loader in IMAGE_LOADERS.values():
        if not loader.is_supported():
            continue

        if loader.can_load_image(file_path):
            return loader

    # Put this after we check the loaders in-case the user registered a loader that knows how to parse
    #  whatever gobbledygook file path they came up with.
    first_missing_segment = first_invalid_path_segment(file_path)
    if first_missing_segment is not None:
        msg = (
            f"The image at '{file_path}' could not be opened by any loader."
            " It does not exist on disk. This is likely why the loaders failed."
            f" The first invalid segment was: '{first_missing_segment}'."
        )
        raise FileNotFoundError(msg)

    msg = f"No registered image loader was able to open {file_path}. Attempted to use: {list(IMAGE_LOADERS)}"
    raise RuntimeError(msg)


def get_image_loader(
    loader_name_or_type: str | type[ImageLoader],
    file_path: PathLike | None = None,
) -> type[ImageLoader]:
    """Get an image loader object.

    There are three use-cases.
        - The user passes in a string, which is the name of a loader. (e.g., "PilLoader")
        - The user passes in an ImageLoader type. (e.g., `PILLoader`)
        - The user passes in "auto" and a file_path, which tries the known loaders in priority order until one succeeds.

    Args:
        loader_name_or_type (tp.Union[str, type[ImageLoader]]): The name of a loader or "auto", or an ImageLoader type.
        file_path (PathLike, optional): If `loader_name_or_type=='auto'`, the file-name to use for automatic loader
            selection.

    Raises:
        ValueError: If the loader name is "auto" and file_path is None; if an unknown string is provided; if neither a
            string nor an ImageLoader type is provided.

    Returns:
        type[ImageLoader]: The requested ImageLoader type or an appropriate one if "auto" was selected.
    """
    if isinstance(loader_name_or_type, str):
        lower_name = loader_name_or_type.lower()
        if lower_name == "auto":
            if file_path is None:
                msg = "`file_path` must be provided if `loader_name_or_type is None`."
                raise ValueError(msg)
            return get_image_loader_for_file_path(file_path)

        if lower_name in IMAGE_LOADERS:
            return IMAGE_LOADERS[lower_name]

        msg = (
            f"loader_name_or_type, if a string, must be one of {tuple(IMAGE_LOADERS)} or 'auto'."
            f" Got {loader_name_or_type}."
        )
        raise ValueError(msg)

    # Need to do the isinstance(type) check because issubclass raises if the input argument isn't a type.
    if not isinstance(loader_name_or_type, type) or not issubclass(loader_name_or_type, ImageLoader):
        msg = (
            "If `loader_name_or_type` is not a string, it must be a type of ImageLoader."
            f" Got {type(loader_name_or_type)}."
        )
        raise ValueError(msg)

    # assert issubclass(loader_name_or_type, ImageLoader)
    return loader_name_or_type


def load_image(
    file_path: PathLike,
    window: WindowType = None,
    out_shape: OutShapeType = None,
    resample_factor: ResampleType = None,
    *,
    image_loader: str | type[ImageLoader] = "auto",
) -> Image.Image:
    """Loads an image using the selected backend, returning a `PIL.Image.Image`.

    Args:
        file_path: Path to the image file.
        window: Optional bounding box to extract from the image as the tuple
            (top-left x, top-left y, width, height). Some loaders may be able to load this region
            into memory without loading the entire image from disk.
        out_shape: Optional (width, height) to use for the output image. If not provided, the image will be loaded
            at its native resolution. Mutually exclusive with resample_factor. Pass tuple args as (col, row).
        resample_factor: Optional resampling factor to use for the output image. If not provided, the image
            will be loaded at its native resolution. Mutually exclusive with out_shape. Pass tuple args as (col, row).
        image_loader: The name of a loader to use, or "auto", or an ImageLoader type.

    Returns:
        A PIL.Image.Image object in RGB format with the image data.

    Raises:
        FileNotFoundError: If there is no file at file_path.
        RuntimeError: If the file could not be loaded for some other reason.
        ValueError: If `image_loader` is invalid.
    """
    return get_image_loader(image_loader, file_path).load(file_path, window, out_shape, resample_factor)


def load_image_as_numpy(
    file_path: PathLike,
    *,
    window: WindowType = None,
    out_shape: OutShapeType = None,
    resample_factor: ResampleType = None,
    image_loader: str | type[ImageLoader] = "auto",
) -> np.ndarray:
    """Loads an image using the selected backend, returning a `np.ndarray`.

    Args:
        file_path: Path to the image file.
        window: Optional bounding box to extract from the image as the tuple
            (top-left x, top-left y, width, height). Some loaders may be able to load this region
            into memory without loading the entire image from disk.
        out_shape: Optional (width, height) to use for the output image. If not provided, the image will be loaded
            at its native resolution. Mutually exclusive with resample_factor.
            Pass tuple args as (col/width, row/height).
        resample_factor: Optional resampling factor to use for the output image. If not provided, the image
            will be loaded at its native resolution. Mutually exclusive with out_shape.
            Pass tuple args as (col/width, row/height).
        image_loader: The name of a loader to use, or "auto", or an ImageLoader type.

    Returns:
        A np.ndarray object in HWC format with the image data.

    Raises:
        FileNotFoundError: If there is no file at file_path.
        RuntimeError: If the file could not be loaded for some other reason.
        ValueError: If `image_loader` is invalid.
    """
    return get_image_loader(image_loader, file_path).load_as_numpy(file_path, window, out_shape, resample_factor)


@tp.overload
def yield_windows(
    file_path: PathLike, windows: tp.Iterable[WindowType], *, image_loader: str | type[ImageLoader] = ...
) -> tp.Generator[npt.NDArray]: ...


@tp.overload
def yield_windows(
    file_path: PathLike,
    windows: tp.Iterable[WindowType],
    out_type: tp.Literal["np"],
    *,
    image_loader: str | type[ImageLoader] = ...,
) -> tp.Generator[npt.NDArray]: ...


@tp.overload
def yield_windows(
    file_path: PathLike,
    windows: tp.Iterable[WindowType],
    out_type: tp.Literal["pil"],
    *,
    image_loader: str | type[ImageLoader] = ...,
) -> tp.Generator[Image.Image]: ...


def yield_windows(
    file_path: PathLike,
    windows: tp.Iterable[WindowType],
    out_type: tp.Literal["pil", "np"] = "np",
    *,
    image_loader: str | type[ImageLoader] = "auto",
):
    """Yield one or more windowed regions from a single image as numpy arrays or PIL images.

    Args:
        file_path: Path to the image file.
        windows: Iterable of windows to extract from the given image.
        out_type: One of ('pil', 'np') denoting if output images should be PIL Images or (HWC) numpy arrays.
        image_loader: The name of a loader to use, or "auto", or an ImageLoader type.
    """
    yield from get_image_loader(image_loader, file_path).yield_windows(file_path, windows, out_type=out_type)
