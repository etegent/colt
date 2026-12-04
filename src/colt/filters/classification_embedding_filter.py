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
from collections.abc import Iterable

import numpy as np
import torch
import typing_extensions as tp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import BaseCrossValidator, check_cv, cross_val_predict
from tqdm import tqdm

from colt.data.coco import Coco
from colt.data.dataset import Dataset
from colt.data.utils.image_loaders import get_image_loader
from colt.embedding import get_clip_embedder, get_embedding_map, pil_chip_dataloader
from colt.filters import Filter, FilterOutput


class ClassificationEmbeddingFilter(Filter):
    """Filter out mis-classification noise by training a model on calculated truth annotation embeddings.

    Filter can utilize any Scikit Learn style model with a fit and predict_proba method.

    Embeddings for TRUTH annotations can be passed manually, but if none are provided then CLIP embeddings will
    be calculated at runtime
    """

    def __init__(self, classifier, cv: Iterable | int | BaseCrossValidator = 5):
        """Initialize the Classification filter.

        Args:
            classifier: a Scikit Learn style classifier with a fit and predict_proba method
            cv: a cross validator or a number of folds desired. If int is passed a cross validator will be generated on
                the fly. Default is 5-fold Cross Validation.
        """
        self.classifier = classifier
        self.cv = cv

    @tp.override
    def __call__(self, ds: Dataset, cached_embed: torch.Tensor | None = None) -> FilterOutput:
        ds.associate2()

        embeddings = self._embed(ds.truth) if cached_embed is None else cached_embed
        if embeddings.shape[0] != len(ds.truth.annotations):
            msg = (
                f"`embeddings` provided to {self.__class__.__name__} had N={embeddings.shape[0]} embedding vectors."
                f"Expected to have n_truth_annotations={len(ds.truth.annotations)} embedding vectors."
            )
            raise ValueError(msg)

        pred_to_truth_associations = ds.get_associations(best_assoc_per_pred=True)
        embed_map = get_embedding_map(ds.truth)
        embedding_to_annotation_index_map = {}
        embedding_labels = np.zeros(len(embed_map.values()), dtype=np.int32)

        # create embedding label array as well as a map that maps an embedding back to the
        # corresponding annotation
        for annotation_index, ann in enumerate(ds.truth.annotations):
            label = ann.category_id
            embed_idx = embed_map[ann.id]
            embedding_labels[embed_idx] = label
            embedding_to_annotation_index_map[embed_idx] = annotation_index

        embedding_label_tensor = torch.from_numpy(embedding_labels)

        # calculate the class order map so we know what class corresponds to what index
        # in the predict_proba output
        class_order_map = np.unique(embedding_label_tensor)

        # create the cross validator, Note if self.cv is already a CrossValidator class
        # then this function will just pass through the existing cv
        cross_validator = check_cv(self.cv, embedding_label_tensor, classifier=True)

        model_predictions = cross_val_predict(
            self.classifier, embeddings, embedding_label_tensor, cv=cross_validator, method="predict_proba"
        )

        truth_probs, pred_probs = ds.get_drop_prob_array()

        # model results should be in same order so we can loop the embeddings and use their index
        for idx, _ in enumerate(embeddings):
            model_prediction = model_predictions[idx]

            # find the index of the class we want from the class_order map
            given_label = np.where(class_order_map == embedding_label_tensor[idx].item())[0][0]

            # get probability for guessed class
            predicted_proba = model_prediction[given_label]
            drop_proba = 1 - predicted_proba

            # get the index of the truth annotation of the current embedding
            annot_index = embedding_to_annotation_index_map[idx]

            # set the truth drop probaility for the given sample
            truth_probs[annot_index] = drop_proba

            # set drop probabilities for all associated preds to the same value
            truth_id = ds.truth.annotations[annot_index].id
            associated_pred_idxs = pred_to_truth_associations.loc[pred_to_truth_associations["truth_id"] == truth_id][
                "pred_idx"
            ].to_list()

            pred_probs[associated_pred_idxs] = drop_proba

        # ignore truth annotations
        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
        return FilterOutput(
            ds.truth_ids,
            ds.pred_ids,
            truth_probs,
            pred_probs,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={
                "source_name": self.__class__.__name__,
                "source_kwargs": {"classifier": self.classifier, "cv": self.cv},
            },
        )

    def _embed(self, ds: Coco) -> torch.Tensor:
        """Embed the given Coco's annotations.

        Returns:
            Tensor of shape (N, D); N is the number of annotations in `ds`. D is dependent on the embedder.
        """
        model = get_clip_embedder()
        loader = get_image_loader("auto", ds.images[0].file_name)
        pil_data_loader = pil_chip_dataloader(ds, loader, batch_size=64, pad_amount=0, square_chip=False)

        embeds = []
        # embed image chips
        with torch.inference_mode():
            for image_batch in tqdm(pil_data_loader, desc="Embedding prediction chips"):
                embeds.extend(model(image_batch).cpu())

        return torch.stack(embeds)


def BaseClassificationEmbeddingFilter() -> ClassificationEmbeddingFilter:
    """Default CLassification Filter that uses a Logistic Regression Model from SKLearn.

    Returns:
        Returns a Classification Embedding Filter that uses a Logistic regression model.
    """
    logreg = LogisticRegression(max_iter=1000)
    return ClassificationEmbeddingFilter(classifier=logreg, cv=5)
