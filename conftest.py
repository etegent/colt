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
import pytest
from torch import Tensor

from colt._testing import synthetic_data
from colt.data import Dataset
from colt.data.coco import Coco, CocoAnnotation


@pytest.fixture(name="synthetic_truth_full", scope="session")
def get_synthetic_truth_full() -> Coco:
    """Fuller set of synthetic truth data with supercategories and bounding boxes."""
    return synthetic_data.generate_truth(
        images=10, samples_per_image=10, classes=5, supercategories=2, is_bbox=True, shuffle_category_ids=True, seed=42
    )


@pytest.fixture(name="synthetic_truth_lite", scope="session")
def get_synthetic_truth_lite() -> Coco:
    """Smaller set of synthetic truth data without supercategories and bounding boxes."""
    return synthetic_data.generate_truth(
        images=5, samples_per_image=10, classes=3, supercategories=0, is_bbox=False, shuffle_category_ids=True, seed=42
    )


@pytest.fixture(name="synthetic_dataset_full", scope="session")
def get_synthetic_dataset_full() -> Dataset:
    """Fuller synthetic dataset with supercategories and bounding boxes."""
    return synthetic_data.generate_dataset(
        images=10, samples_per_image=10, classes=5, supercategories=2, is_bbox=True, shuffle_category_ids=True, seed=42
    )


@pytest.fixture(name="synthetic_dataset_full_preds", scope="session")
def get_synthetic_dataset_full_preds(synthetic_dataset_full) -> Dataset:
    """Fuller synthetic dataset with supercategories and bounding boxes."""
    return synthetic_dataset_full.preds


@pytest.fixture(name="synthetic_dataset_full_truth", scope="session")
def get_synthetic_dataset_full_truth(synthetic_dataset_full) -> Dataset:
    """Fuller synthetic dataset with supercategories and bounding boxes."""
    return synthetic_dataset_full.truth


@pytest.fixture(name="synthetic_dataset_one_category", scope="session")
def get_synthetic_dataset_one_category() -> Dataset:
    """Fuller synthetic dataset with supercategories and bounding boxes."""
    return synthetic_data.generate_dataset(
        images=5, samples_per_image=10, classes=1, supercategories=0, is_bbox=True, shuffle_category_ids=False, seed=42
    )


@pytest.fixture(name="synthetic_dataset_lite_no_shuffle", scope="session")
def get_synthetic_dataset_lite_no_shuffle() -> Dataset:
    """Synthedic dataset with no shuffle or supercategories."""
    return synthetic_data.generate_dataset(
        images=10, samples_per_image=10, classes=5, supercategories=0, is_bbox=True, shuffle_category_ids=False, seed=42
    )


@pytest.fixture(name="synthetic_dataset_lite_no_shuffle_truth_embeddings", scope="session")
def get_synthetic_dataset_lite_no_shuffle_truth_embeddings(synthetic_dataset_lite_no_shuffle) -> Tensor:
    """Truth Embeddings for synthetic_dataset_lite_no_shuffle."""
    return synthetic_data.generate_truth_embeddings(ds=synthetic_dataset_lite_no_shuffle, seed=42, n_features=40)


@pytest.fixture(name="synthetic_dataset_lite_no_shuffle_pred_embeddings", scope="session")
def get_synthetic_dataset_lite_no_shuffle_pred_embeddings(synthetic_dataset_lite_no_shuffle) -> Tensor:
    """Truth Embeddings for synthetic_dataset_lite_no_shuffle."""
    return synthetic_data.generate_pred_embeddings(ds=synthetic_dataset_lite_no_shuffle, seed=42, n_features=40)


@pytest.fixture(name="synthetic_dataset_full_truth_embeddings", scope="session")
def get_synthetic_dataset_full_truth_embeddings(synthetic_dataset_full) -> Tensor:
    """Truth Embeddings for synthetic_dataset_lite_no_shuffle."""
    return synthetic_data.generate_truth_embeddings(ds=synthetic_dataset_full, seed=42, n_features=40)


@pytest.fixture(name="synthetic_dataset_full_pred_embeddings", scope="session")
def get_synthetic_dataset_full_pred_embeddings(synthetic_dataset_full) -> Tensor:
    """Truth Embeddings for synthetic_dataset_lite_no_shuffle."""
    return synthetic_data.generate_pred_embeddings(ds=synthetic_dataset_full, seed=42, n_features=40)


@pytest.fixture(name="synthetic_dataset_lite", scope="session")
def get_synthetic_dataset_lite() -> Dataset:
    """Smaller synthetic dataset without supercategories and bounding boxes."""
    return synthetic_data.generate_dataset(
        images=5, samples_per_image=10, classes=3, supercategories=0, is_bbox=False, shuffle_category_ids=True, seed=42
    )


@pytest.fixture(name="dummy_annot")
def get_dummy_annot() -> CocoAnnotation:
    return CocoAnnotation(id=100, image_id=0, category_id=0, bbox=[0, 0, 0, 0], iscrowd=0)
