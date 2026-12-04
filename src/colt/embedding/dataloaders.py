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
"""Dataloader for feature extractors."""

import numpy as np
import torch
import tqdm
import typing_extensions as tp
from torch.utils.data import DataLoader, TensorDataset

from colt.data.coco import Coco
from colt.data.utils.image_loaders import ImageLoader, get_image_loader

from .datasets import ImageChipDataset
from .utils import Resize, square_and_pad_windows


class ChipLoader(tp.Protocol):
    """Interface for getting an object capable of producing image chips."""

    def __call__(
        self,
        coco_ds: Coco,
        image_loader: type[ImageLoader] | str,
        batch_size: int,
        num_workers: int,
        chip_shape: int,
        pad_amount: int,
        square_chip: bool,
    ) -> tp.Iterable:
        """Call the loader.

        Args:
            coco_ds: Coco to get annotation chips from.
            image_loader: Colt image loader to load annotation chips with.
            batch_size: Number of annotation chips in a batch. Default is 64.
            num_workers: Number of workers to supply to the dataloader.
            chip_shape: Side length of the produced chip.
            pad_amount: Amount of padding to add to the chip.
            square_chip: Whether bounding boxes should be squared prior to being chipped.

        Returns:
            A DataLoader or a Generator that produce image chips.
        """
        ...


def tensor_chip_dataloader(
    coco_ds: Coco,
    image_loader: type[ImageLoader] | str = "auto",
    batch_size: int = 64,
    num_workers: int = 0,
    chip_shape: int = 64,
    pad_amount: int = 0,
    square_chip: bool = True,
):
    """Get a DataLoader for TensorDataset to iterate batches of annation image chips.

    Notes:
        N = number of annotations in coco_ds
        C = number of channels
        W = width of first annotation bounding box
        H = height of first annotations bounding box.

    Args:
        coco_ds: Coco to get annotation chips from.
        image_loader: Colt image loader to load annotation chips with.
        batch_size: Number of annotation chips in a batch. Default is 64.
        num_workers: Number of workers to supply to the dataloader.
        chip_shape: Side length of the produced chip.
        pad_amount: Amount of padding to add to the chip.
        square_chip: Whether bounding boxes should be squared prior to being chipped.

    Returns:
        DataLoader of TensorDataset where each sensor has shape (N, C, W, H)
    """
    _image_loader = get_image_loader(image_loader, coco_ds.images[0].file_name)

    resize = Resize(chip_shape)

    channels = _image_loader.load_as_numpy(coco_ds.images[0].file_name, (1, 1)).shape[2]
    chips = np.empty(shape=(len(coco_ds.annotations), chip_shape, chip_shape, channels))

    i = 0
    for img, anns in tqdm.tqdm(coco_ds.iter.images_and_annotations, total=len(coco_ds.images)):
        windows = np.array([ann.bbox for ann in anns])

        # Skip images with no annotations
        if len(windows) == 0:
            continue

        # Ensure windows is always 2d, even with a single annotation
        if windows.ndim == 1:
            windows = windows.reshape(1, -1)

        w, h = img.width, img.height

        if (w is None) or (h is None):
            w, h = _image_loader.get_image_shape(img.file_name)

        square_and_pad_windows(windows, w, h, pad_amount, square_chip)

        for chip in _image_loader.yield_windows(img.file_name, windows, "np"):
            chip = resize(chip)
            chips[i] = chip
            i += 1

    # Make tensor and convert N, W, H, C -> N, C, W, H
    tensors = torch.tensor(chips, dtype=torch.float32).movedim(3, 1)
    ds = TensorDataset(tensors)
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers)


def pil_chip_dataloader(
    coco_ds: Coco,
    image_loader: type[ImageLoader] | str = "auto",
    batch_size: int = 64,
    num_workers: int = 0,
    chip_shape: int = 64,
    pad_amount: int = 0,
    square_chip: bool = True,
) -> DataLoader:
    """Iterate batches of a ImageChipDataset built from a Coco.

    Args:
        coco_ds: Coco to get annotation chips from.
        image_loader: Colt image loader to load annotation chips with.
        batch_size: Number of annotation chips in a batch. Default is 64.
        num_workers: Number of workers to supply to the dataloader.
        chip_shape: Side length of the produced chip.
        pad_amount: Amount of padding to add to the chip.
        square_chip: Whether bounding boxes should be squared prior to being chipped.

    Yields:
        Batches of PIL image chips.
    """
    ds = ImageChipDataset(
        coco_ds,
        image_loader,
        chip_shape,
        pad_amount,
        square_chip,
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, collate_fn=lambda batch: batch)
