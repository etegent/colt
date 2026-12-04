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
"""Feature extractors for image embedding."""

from os import PathLike

import torch
import typing_extensions as tp
from PIL.Image import Image
from torchvision.transforms import v2 as tv2

from colt.data.coco import Coco

StrPath: tp.TypeAlias = str | PathLike[str]


DEFAULT_DEVICE: tp.Final = "cuda" if torch.cuda.is_available() else "cpu"


def get_clip_embedder(device: str = DEFAULT_DEVICE):
    """Get callable that embeds a batch of image tensors with CLIP.

    Comptatible with :func:`colt.embedding.pil_chip_dataloader`.

    Notes:
        Uses OpenAI's CLIP implementation: https://github.com/openai/CLIP
        Install `clip` optional dependency to use.

    Args:
        device: Device to store clip model on.

    Returns:
        Callable that processes and embeds images with CLIP.
    """
    try:
        import clip
    except ModuleNotFoundError as e:
        msg = "CLIP could not be imported. Make sure to install its dependencies with pip install colt[clip]"
        raise ImportError(msg) from e
    model, preprocess_function = clip.load("ViT-B/32", device=device)
    model.eval()
    # Remove the to_rgb conversion bc it requires a PIL image
    preprocess_function.transforms[2] = tv2.RGB()
    # Remove the ToTensor transform bc already tensor
    preprocess_function.transforms.pop(3)
    to_tensor = tv2.Compose([tv2.ToImage(), tv2.ToDtype(torch.float32, scale=True)])

    def embed(images: list[Image]) -> torch.Tensor:
        image_batch = torch.stack([to_tensor(img) for img in images])
        input = preprocess_function(image_batch).to(device)
        return model.encode_image(input)

    return embed


def get_embedding_map(gc: Coco) -> dict[int, int]:
    """Get a mapping of annotation id to embedding array index for a Coco dataset.

    Args:
        gc: The Coco whose annotations mapping will be over.

    Returns:
        Dictionary where each key is an annotation id and each value is it's index into COLT-produced embedding arrays.
    """
    # TODO: This is coupled to _our_ code for producing embeddings. We should standarize.
    # I think I would prefer sorted by annotation ID. We also do same order as in gc.annotations.
    annotation_gen = (ann for img in gc.images for ann in gc.get_annotations_by_image(img))
    return {ann.id: i for i, ann in enumerate(annotation_gen)}
