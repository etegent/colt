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
"""Datasets for feature extractors."""

import numpy as np
from torch.utils.data import Dataset

from colt.data.coco import Coco
from colt.data.utils.image_loaders import ImageLoader, get_image_loader

from .utils import Resize, square_and_pad_windows


class ImageChipDataset(Dataset):
    """Dataset of Annotation Chips loaded as PIL images."""

    def __init__(
        self,
        coco_ds: Coco,
        image_loader: type[ImageLoader] | str = "auto",
        chip_shape: int = 64,
        pad_amount: int = 0,
        square_chip: bool = True,
    ):
        """Instantiate Dataset with Coco containing annotations.

        Args:
            coco_ds: Coco to get annotation chips from.
            transform: Optional torchvision transform to apply to the samples.
            image_loader: Colt image loader to load annotation chips with.
            chip_shape: Side length of the produced chip.
            pad_amount: Amount of padding to add to the chip.
            square_chip: Whether bounding boxes should be squared prior to being chipped.
        """
        self.image_loader = get_image_loader(image_loader, coco_ds.images[0].file_name)

        # get window to read for each annotation, pad them if padding is provided
        self.image_files = []
        self.windows = []
        for image in coco_ds.images:
            these_windows = np.array([ann.bbox for ann in coco_ds.get_annotations_by_image(image)])

            # Skip images with no annotations
            if len(these_windows) == 0:
                continue

            # Ensure these_windows is always 2d, even with a single annotation
            if these_windows.ndim == 1:
                these_windows = these_windows.reshape(1, -1)

            w, h = image.width, image.height

            if (w is None) or (h is None):
                w, h = self.image_loader.get_image_shape(image.file_name)

            square_and_pad_windows(these_windows, w, h, pad_amount, square_chip)

            self.windows.extend(these_windows.tolist())
            # Keep these lists parallel
            self.image_files.extend([image.file_name] * len(these_windows))

        self.transform = Resize(chip_shape)

    def __getitem__(self, index):
        """Return a PIL Image at the given index in self.image_files."""
        img_f = self.image_files[index]
        window = self.windows[index]
        image = self.image_loader.load(img_f, window=window)

        if self.transform:
            image = self.transform(image)

        return image

    def __len__(self):
        """Return number of annotations in coco_ds."""
        return len(self.windows)
