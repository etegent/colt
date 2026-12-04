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
import json
from pathlib import Path

import requests
from PIL import Image

from colt.data.coco import Coco, CocoAnnotation
from colt.embedding.datasets import ImageChipDataset


# This test requires opening a real image--cannot use synthetic tests yet
def test_ImageChipDataloader():
    url = "https://images.pdimagearchive.org/collections/comic-natural-history/stephens-natural-history-26.jpg"
    path = "image.jpg"

    response = requests.get(url)
    with open(path, "wb") as file:
        file.write(response.content)
    img = Image.open(path)
    width, height = img.size
    test = {
        "info": {
            "version": "1",
            "date_created": "2026-11-10T22:49:17.182256+00:00",
            "year": "2026",
            "metadata": {"old_date": "2026-11-10T22:49:17.182256+00:00", "old_year": "2026"},
        },
        "images": [{"id": 1, "file_name": f"./{path}", "width": width, "height": height, "metadata": {"faked": True}}],
        "categories": [{"id": 1, "name": "cat_1"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [37.0, 323.0, 9.0, 35.0],
                "iscrowd": 0,
                "area": 352.0,
                "num_keypoints": 0,
                "metadata": {"confidence": 0.28111477184623557},
            }
        ],
    }
    with open("test.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=4)
    coco_json = Coco.from_json_file("test.json", default_extra_key_strategy="exclude")
    cat_id = coco_json.annotations[0].category_id
    # remove all annotations to test that it skips all that have no annot
    coco_json.annotations = []
    annot = CocoAnnotation(1, 1, cat_id, [1, 2, 3, 4], 0)

    # purposefully make bad dim to test the reshape
    annot.bbox = [0, 0, 4, 4]
    coco_json.add_annotation(annot)
    chip_dataset = ImageChipDataset(coco_json)
    assert len(chip_dataset.windows) == 1
    assert chip_dataset.windows[0] == [0, 0, 4, 4]
    assert len(chip_dataset.image_files) == 1
    file = Path("test.json")
    file.unlink()
    file = Path("image.jpg")
    file.unlink()
