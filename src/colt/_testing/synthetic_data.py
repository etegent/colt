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
"""Utilities for generating synthetic data."""

import random
from copy import deepcopy

import numpy as np
import torch
from sklearn.datasets import make_blobs
from sklearn.preprocessing import normalize

from colt.data import Dataset
from colt.data.coco import Coco, CocoAnnotation, CocoCategory, CocoImage


def generate_truth(
    images=5, samples_per_image=10, classes=1, supercategories=0, is_bbox=True, shuffle_category_ids=True, seed=42
) -> Coco:
    """Generate a synthetic Coco file for truth annotations/imagery."""
    random.seed(seed)
    n_samples = images * samples_per_image

    x, y = 1000, 1000
    buffer_w, buffer_h = 50, 50

    base_images, _ = make_blobs(n_samples=classes, centers=classes, cluster_std=0.0, random_state=seed)
    _, y_labels = make_blobs(n_samples=n_samples, centers=base_images, cluster_std=0.5, random_state=seed)

    category_map = {}
    for cat in range(classes):
        # Getting a -1 represents having no supercategory
        scat = random.randrange(-1, supercategories)
        # TODO: This code can generate cycles, which seems bad.
        category_map[cat] = f"cat-{scat}" if scat > -1 else None

    images = [CocoImage(id=id, file_name=f"img_{id}.tif", width=x, height=y) for id in range(images)]
    categories = [CocoCategory(id=cat, name=f"cat-{cat}", supercategory=scat) for cat, scat in category_map.items()]
    if shuffle_category_ids:
        random.shuffle(categories)
    annotations: list[CocoAnnotation] = []

    ## Build Truth
    ds_truth = Coco()
    for id, label in enumerate(y_labels):  # a lot of this is for random bbox--if you don't need it, use one without
        image_id = id // samples_per_image
        if is_bbox:
            x_cord = random.uniform(buffer_w, x - buffer_w)
            y_cord = random.uniform(buffer_h, y - buffer_h)
            width = random.uniform(buffer_w / 10, buffer_w)
            height = random.uniform(buffer_h / 10, buffer_h)
            area = width * height

        annotations.append(
            CocoAnnotation(
                id=id,
                image_id=image_id,
                category_id=int(label),
                bbox=[x_cord, y_cord, width, height] if is_bbox else [],
                iscrowd=0,
                area=area if is_bbox else 0,
            )
        )

    ds_truth.add_images(images)
    ds_truth.add_categories(categories)
    ds_truth.add_annotations(annotations)
    return ds_truth


def generate_dataset(
    images=5, samples_per_image=10, classes=1, supercategories=0, is_bbox=True, shuffle_category_ids=True, seed=42
) -> Dataset:
    """Generate a synthetic COLT Dataset.

    Predictions are perfectly localized but may have an incorrect category.
    """
    random.seed(seed)
    n_samples = images * samples_per_image

    x, y = 1000, 1000
    buffer_w, buffer_h = 50, 50

    # Create a prototype for each class, each of which is distributed uniformly in the 64d hypercube on [-10, 10].
    base_images, _ = make_blobs(n_samples=classes, n_features=64, centers=classes, cluster_std=0.0, random_state=seed)
    # Normalize those prototypes to unit length vectors.
    class_images = normalize(base_images, norm="l2")

    # Using the above prototypes as the cluster centroids, sample an "embedding" for each annotation (also in 64D).
    # X_raw is a (N_samples, 64) embedding matrix. y_labels is the assigned class index.
    X_raw, y_labels = make_blobs(
        n_samples=n_samples, n_features=64, centers=class_images, cluster_std=0.5, random_state=seed
    )
    # And normalize those too.
    X_embed = normalize(X_raw, norm="l2")

    category_map = {}
    for cat in range(classes):
        # Getting a -1 represents having no supercategory
        scat = random.randrange(-1, supercategories)
        category_map[cat] = f"cat-{scat}" if scat > -1 else None

    images = [CocoImage(id=id, file_name=f"img_{id}.tif", width=x, height=y) for id in range(images)]
    categories = [CocoCategory(id=cat, name=f"cat-{cat}", supercategory=scat) for cat, scat in category_map.items()]
    if shuffle_category_ids:
        random.shuffle(categories)
    annotations: list[CocoAnnotation] = []

    def apply_softmax(row):
        e_x = np.exp(row - np.max(row, axis=1, keepdims=True))
        return e_x / np.sum(e_x, axis=1, keepdims=True)

    ## Build Truth

    for idx, label in enumerate(y_labels):  # a lot of this is for random bbox--if you don't need it, use one without
        image_id = idx // samples_per_image
        if is_bbox:
            x_cord = random.uniform(buffer_w, x - buffer_w)
            y_cord = random.uniform(buffer_h, y - buffer_h)
            width = random.uniform(buffer_w / 10, buffer_w)
            height = random.uniform(buffer_h / 10, buffer_h)
            area = width * height

        annotations.append(
            CocoAnnotation(
                id=idx,
                image_id=image_id,
                category_id=int(label),
                bbox=[x_cord, y_cord, width, height] if is_bbox else [],
                iscrowd=0,
                area=area if is_bbox else 0,
            )
        )
    ds_truth = Coco(images=images, categories=categories, annotations=annotations)

    ## Build Predictions

    # To simulate our predictions, we assume perfect localization (same bboxes) but use different confidences
    #  computed based on cosine similarity between the "embeddings" and class prototypes.
    TEMPERATURE = 15
    similarity_matrix = np.dot(X_embed, class_images.T)
    probabilities = apply_softmax(similarity_matrix * TEMPERATURE)
    pred_categories = np.argmax(probabilities, axis=1).tolist()
    pred_confidences = np.max(probabilities, axis=1).tolist()

    pred_annotations = deepcopy(annotations)
    for idx in range(n_samples):
        pred_annotations[idx].category_id = pred_categories[idx]
        pred_annotations[idx].metadata = {
            "score": pred_confidences[idx],
            "confidence": pred_confidences[idx],
        }

    ds_pred = Coco(images=images, categories=categories, annotations=pred_annotations)

    return Dataset(ds_truth, ds_pred, 10)


def _generate_embeddings(cc: Coco, seed: int = 42, n_features: int = 40):
    """Generate plausible embeddings for the ground truth."""
    temp_classes = np.zeros(len(cc.categories), dtype=np.int32)

    # TODO: This assumes ds.categories are contiguous from [0, N).
    for ann in cc.annotations:
        temp_classes[ann.category_id] += 1

    # Assign plausible embeddings to each annotation based on its GT category ID.
    X_raw, labels = make_blobs(n_samples=temp_classes, n_features=n_features, cluster_std=0.0, random_state=seed)
    embeds = normalize(X_raw, norm="l2")

    class_embedding_list_map = {}
    for cls in cc.categories:
        class_embedding_list_map[cls.id] = embeds[np.flatnonzero(labels == cls.id)].tolist()

    # Copy the embedding generation logic to ensure everything is properly lined up!
    return_embeds = []
    annotation_gen = (ann for img in cc.images for ann in cc.get_annotations_by_image(img))
    for _idx, ann in enumerate(annotation_gen):
        cat_id = ann.category_id
        return_embeds.append(class_embedding_list_map[cat_id].pop())

    return torch.from_numpy(np.array(return_embeds))


def generate_truth_embeddings(ds: Dataset, seed: int = 42, n_features=40):
    """Generate plausible embeddings for the ground truth in a Dataset."""
    return _generate_embeddings(ds.truth, seed=seed, n_features=n_features)


def generate_pred_embeddings(ds: Dataset, seed: int = 42, n_features=40):
    """Generate plausible embeddings for the predictions in a Dataset."""
    return _generate_embeddings(ds.preds, seed=seed, n_features=n_features)
