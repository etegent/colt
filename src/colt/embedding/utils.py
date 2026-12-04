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
"""Utility functions for chip loading and sizing."""

import numpy as np
from PIL import Image
from torch.nn import Module


class Resize(Module):
    """Resize the image. Do not necessarily maintain aspect ratio."""

    def __init__(self, size: int, interp=Image.Resampling.BILINEAR):
        """Instantiate the transform.

        Args:
            size (int): The length of the desired longest edge
            interp: PIL Interpolation mode. Default = Image.Resampling.BILINEAR
        """
        super().__init__()
        self.size = size
        self.interp = interp

    def forward(self, image: np.ndarray | Image.Image):
        """Transform the image.

        Args:
            image: The image to transform.

        Returns:
            The transformed image.
        """
        # Convert numpy array to PIL Image and error if not PIL Image
        if isinstance(image, np.ndarray):
            # If float array, convert to uint8 first
            if np.issubdtype(image.dtype, np.floating):
                image = (image * 255).astype(np.uint8)
            # Convert to PIL Image
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            msg = f"Error: image should have type = PIL.Image! Got {type(image)}"
            raise TypeError(msg)
        w, h = image.size[:2]
        new_h, new_w = self.size, self.size

        image = np.array(image.resize((new_h, new_w), self.interp))

        return Image.fromarray(image)


def square_and_pad_windows(
    windows: np.ndarray, image_width: int, image_height: int, pad_amount: int, square: bool = True
):
    """Equally pad an XYWH window on all sides.

    Args:
        windows: (N, 4) array representing N XYWH windows.
        image_width: The width of the image.
        image_height: The height of the image.
        pad_amount: The amount to pad on each side.
        square: Whether to square the chip by making the shorter edge the same as the longer one. Keeps the center
            pixel the same.

    Returns:
        Nothing, it mutates `windows`.
    """
    # Square the chip if requested.
    if square:
        # A (N,) array with indices of the short edge (2 = lower width, 3 = lower height)
        short_edge_mask = np.argmin(windows[:, [2, 3]], axis=1) + 2
        long_edge_mask = np.where(short_edge_mask == 2, 3, 2)

        # The difference in length between the short and long edges
        long_edge_lengths = windows[np.arange(windows.shape[0]), long_edge_mask]
        short_edge_lengths = windows[np.arange(windows.shape[0]), short_edge_mask]
        short_long_difference = long_edge_lengths - short_edge_lengths

        # Reduce the x or y by 1/2 the difference in long edge - short edge
        windows[np.arange(windows.shape[0]), short_edge_mask - 2] = (
            windows[np.arange(windows.shape[0]), short_edge_mask - 2] - short_long_difference / 2
        )

        # Make the w or h equal to the long edge
        windows[np.arange(windows.shape[0]), short_edge_mask] = long_edge_lengths

    pad_left = windows[:, 0] - pad_amount
    left_mask = pad_left > 0
    windows[left_mask, 0] = pad_left[left_mask]
    windows[~left_mask, 0] = np.zeros_like(pad_left)[~left_mask]

    pad_right = windows[:, 0] + windows[:, 2] + (2 * pad_amount)
    right_mask = pad_right < image_width
    windows[right_mask, 2] = pad_right[right_mask]
    windows[~right_mask, 2] = (np.ones_like(pad_right) * image_width)[~right_mask]
    windows[:, 2] -= windows[:, 0]

    pad_top = windows[:, 1] - pad_amount
    top_mask = pad_top > 0
    windows[top_mask, 1] = pad_top[top_mask]
    windows[~top_mask, 1] = np.zeros_like(pad_top)[~top_mask]

    pad_bottom = windows[:, 1] + windows[:, 3] + (2 * pad_amount)
    bottom_mask = pad_bottom < image_height
    windows[bottom_mask, 3] = pad_bottom[bottom_mask]
    windows[~bottom_mask, 3] = (np.ones_like(pad_bottom) * image_height)[~bottom_mask]
    windows[:, 3] -= windows[:, 1]
