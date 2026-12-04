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
from __future__ import annotations

import copy

import matplotlib.pyplot as plt
import numpy as np
import torch
import typing_extensions as tp
from mpl_toolkits.axes_grid1 import ImageGrid
from scipy.spatial.distance import cdist
from torchvision.transforms import Resize
from tqdm import tqdm

from colt.data.utils import image_loaders as il
from colt.filters import Filter, FilterOutput

if tp.TYPE_CHECKING:
    from colt.data import Dataset
    from colt.data.coco import ImageSpec
    from colt.embedding.dataloaders import ChipLoader

    from . import SimilarityAlgorithm
    from . import distance_tools as sim_dist


class SimilarityFilter(Filter):
    """Filter out sparsity noise by analyzing prediction embeddings.

    See the `.defaults` module for pre-configured SimilarityFilters.

    Example:
        ```python
        import torch
        from functools import partial

        from colt.embedding.feature_extractors import get_clip_embedder
        from colt.embedding.dataloaders import pil_chip_dataloader
        from colt.filters.similarity_filter import DistanceToTP, SimilarityAlgorithm, distance_tools

        # This is the colt.filters.similarity_filter.defaults.baseline_algorithm
        baseline_algorithm: SimilarityAlgorithm = DistanceToTP(
            distance_tools.embedding_dist(torch.cdist, p=2),
            distance_tools.embedding_distance_aggregation(distance_tools.get_min_dist),
            distance_tools.min_max_norm
        )

        filter = SimilarityFilter(
            get_clip_embedder(),
            partial(pil_chip_dataloader, batch_size=32),
            baseline_algorithm
        )

        # Or if using cached embeddings
        embedding = torch.load("/path/to/embeddings", "cuda:0")
        # don't need the model or dataloader
        filter = SimilarityFilter(None, None, baseline_algorithm)

        # Use it!
        filter(noisy_dataset, cached_embed=embedding) # call with cached embeddings
        ```


    Filter Process:
        1. Load FA and TP annotation chips via the provided chip dataloader.
        2. Embed FA and TP chips with a feature extractor.
        3. Compute similarity distance of each FA prediction to every TP prediction (default is Euclidean distance).
        4. Aggregate each FA's distances to every TP (current method is taking the minimum distance).
        5. Normalize aggregated distances to 0 to 1 to be used as drop probabilities.
        6. Return prediction drop probabilities in FilterOutput.
        7. In FilterCombiner, a drop_threshold is set. Any false alarms with drop probabilty > threshold are removed.

    Notes:
        - Higher similarity = Smaller distance = More likely to drop prediction.
        - Ensure your dataloader expects the correct bbox format for your Dataset truth Coco and pred Coco.
        - Ensure there are no annotations that fall outside their image bounds by running Coco.validate(),
            otherwise annotation chip loading will not work.
    """

    def __init__(
        self,
        model: tp.Callable[..., torch.Tensor] | None,
        get_dataloader: ChipLoader | None,
        similarity_algorithm: SimilarityAlgorithm,
        process_embedding: sim_dist.DatasetEmbeddingPreprocessingFn | None = None,
        log: bool = False,
        **dataloader_kwargs,
    ):
        """Instantiate filter with your embedding model, dataloader, and similarity algorithm.

        Args:
            model: A callable for embedding prediction chips. Input is the dataloader output. If using cached
                embeddings, can be None. See colt/embedding/feature_extractors.py

            get_dataloader: A callable to get a dataloader instance from a Coco.
                This dataloader provides samples to model. If using cached embeddings, can be None.
                See colt/embedding/dataloaders.py

            similarity_algorithm: The algorithm which assigns drop probabilities to false alarms.
                See colt/filters/similarity_filter/similarity_algorithms.py

            process_embedding: An optional callable to apply post-processing to the prediction embeddings.
                Default is no processing.

            log: Flag to store extra information
                Such as a pd.DataFrame of the FA to TP distance matrix in FilterOutput.
                Located in FilterOutput.metadata["df_FA_TP_dists"]. Default is to not log.
                The dataframe has columns = TP annotation ids and index = FA annotation ids.
                TODO: Does not work when using tp_embedding_path and fa_embedding_path.

            dataloader_kwargs: Other kwargs for get_dataloader e.g. `batch_size` (default=64), `device`
        """
        self.model = model
        self.get_dataloader = get_dataloader
        self.similarity_algorithm = similarity_algorithm
        self.process_embedding = process_embedding
        self.log = log
        self.dataloader_kwargs = dataloader_kwargs

    def __call__(self, ds: Dataset, cached_embed: torch.Tensor | None = None) -> FilterOutput:
        """Call the filter.

        Args:
            ds: The dataset to filter.
            cached_embed: Optional cached prediction embeddings to use.

        Returns:
            The filter output from filtering.
        """
        pred_embed = self._embed(ds) if cached_embed is None else cached_embed
        pred_embed = pred_embed.to(torch.float32)

        if self.process_embedding:
            # Apply processing to embeddings if specified
            pred_embed = self.process_embedding(ds, pred_embed)

        return self._compute_similarity(ds, pred_embed)

    def _embed(self, ds: Dataset) -> torch.Tensor:
        """Embed the given Dataset's prediction chips.

        Returns prediction embeddings
        """
        # get prediction dataloader
        if self.model is None or self.get_dataloader is None:
            msg = "Must provide `model` and `get_dataloader` if `cached_embed` is None."
            raise RuntimeError(msg)

        pred_dataloader = self.get_dataloader(ds.preds, **self.dataloader_kwargs)

        embeds = []
        # embed image chips
        with torch.inference_mode():
            for image_batch in tqdm(pred_dataloader, desc="Embedding prediction chips"):
                embeds.extend(self.model(image_batch).cpu())

        return torch.stack(embeds)

    def _compute_similarity(self, ds: Dataset, embeddings: torch.Tensor):
        """Compute similarity scores from TP and FA embeddings.

        Returns FilterOutput
        """
        drop_df, extra_info = self.similarity_algorithm(ds, embeddings, self.log)

        # Ignore truth annotation and TP prediction drop probabilities
        truth_ignore_mask, pred_ignore_mask = ds.get_ignore_mask_arrays()
        truth_ignore_mask[:] = True

        TP_mask = (drop_df.pred_type == "tp").to_numpy()
        pred_ignore_mask[TP_mask] = True

        truth_probs = np.zeros(ds.n_truth, dtype=np.float32)

        model_name = "<cached_embeddings>" if self.model is None else self.model.__name__
        dl_name = "<cached_embeddings>" if self.get_dataloader is None else self.get_dataloader.__name__
        return FilterOutput(
            truth_ids=ds.truth_ids,
            pred_ids=drop_df.pred_id,
            truth_drop_prob=truth_probs,
            pred_drop_prob=drop_df.drop_prob,
            truth_ignore_mask=truth_ignore_mask,
            pred_ignore_mask=pred_ignore_mask,
            metadata={
                "source_name": "SimilarityFilter",
                "source_kwargs": {
                    "model": model_name,
                    "get_dataloader": dl_name,
                    "similarity_algorithm": self.similarity_algorithm,
                    "process_embedding": None if self.process_embedding is None else self.process_embedding.__name__,
                },
                **extra_info,
            },
        )

    @staticmethod
    def _get_per_FA_thresholds(fa_embed: np.ndarray, metric: str):
        """For each FA, use its most similar FA as threshold.

        FA is flagged as a potential TP if FA is more similar to a TP than it is to other FAs

        Args:
            fa_embed: array of FA embeddings with shape (num_FAs, embedding_size).
            metric: distance metric to use for embedding similarity.

        Returns:
            row wise minimums of inter-FA similarity distances, shape (num_FAs, 1)
        """
        # compute inter FA similarities
        inter_FA_dists = cdist(fa_embed, fa_embed, metric=metric)
        # ignore similarities on the diag, they are 0
        diag_mask = np.eye(*inter_FA_dists.shape, dtype=bool)
        inter_FA_dists[diag_mask] = 999  # set arbitrarily high to ignore in the next step
        # get thresholds per row aka per FA
        row_wise_thresholds = inter_FA_dists.min(axis=1)[:, None]
        return row_wise_thresholds

    def plot_sample(self, ds: Dataset, filter_output: FilterOutput, img: ImageSpec, thresh: float):
        """Plot an image with annotations labeled as kept or filtered.

        Args:
            ds: Dataset to plot an image from.
            filter_output: SimilarityFilter FilterOutput to get dropped prediction information from.
            img: Image file name or id to plot.
            thresh: Drop probability threshold to determine dropped predictions.

        Returns:
            a tuple of (fig, ax)
        """
        img_obj = ds.preds.get_image(img)
        fig, ax = ds.preds.viz.image(img, show_annotations=False)

        anns = ds.preds.get_annotations_by_image(img)
        ann_ids = np.array([ann.id for ann in anns])
        kept = filter_output.threshold("preds", "below", thresh, True)
        filtered = filter_output.threshold("preds", "above", thresh, True)

        kept = ann_ids[np.isin(ann_ids, kept)]
        filtered = ann_ids[np.isin(ann_ids, filtered)]

        kept_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in kept]
        )
        kept_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in kept]
        )
        filtered_xs = np.array(
            [ds.preds.get_annotation(i).bbox[0] + (ds.preds.get_annotation(i).bbox[2] / 2) for i in filtered]
        )
        filtered_ys = np.array(
            [ds.preds.get_annotation(i).bbox[1] + (ds.preds.get_annotation(i).bbox[3] / 2) for i in filtered]
        )

        kept_in_bounds = (kept_xs >= 0) & (kept_xs <= img_obj.width) & (kept_ys >= 0) & (kept_ys <= img_obj.height)
        filtered_in_bounds = (
            (filtered_xs >= 0) & (filtered_xs <= img_obj.width) & (filtered_ys >= 0) & (filtered_ys <= img_obj.height)
        )

        ax.scatter(x=kept_xs[kept_in_bounds], y=kept_ys[kept_in_bounds], color="blue", label="Kept", marker=".", s=50)
        ax.scatter(
            x=filtered_xs[filtered_in_bounds],
            y=filtered_ys[filtered_in_bounds],
            color="red",
            label="Filtered",
            marker="x",
            s=15,
        )
        ax.legend()

        return fig, ax

    @staticmethod
    def visualize(
        ds: Dataset,
        filter_output: FilterOutput,
        FA_annot_id: int = None,
        context_padding: float = 5,
        figsize=(4, 4),
        title_fontsize=10,
        sub_fontsize=5,
    ) -> tuple[ImageGrid, int]:
        """Visualize a FA and its most similar TPs.

        Notes:
            Assumes prediction bboxes are XYWH. TODO: should we assume CXCY or XY?
            To get a FA annot id, use ds.get_FAs()

        Args:
            ds: Dataset to get prediction annotations from.
            filter_output: The filter output from filtering `ds`.
            FA_annot_id: annotation id of an FA to use.
                Default gets an FA for you based on min TP distance per FA.
            context_padding: pad the annotation with more image context on all sides of the bbox.
            figsize: Size of the matplotlib figure.
            title_fontsize: Font size of title.
            sub_fontsize: Font size of sub titles for each chip.

        Returns:
            ImageGrid with FA and 3 TPs plotted, the FA annotation id used.
        """
        df_FA_TP_dists = filter_output.metadata.get("df_FA_TP_dists")
        if df_FA_TP_dists is None:
            msg = "Missing 'df_FA_TP_dists' in filter_output.metadata. Recompute filter_output with self.log=True."
            raise ValueError(msg)

        top_K = 3

        if FA_annot_id is None:
            # FA_annot_id = df_FA_TP_dists.min(axis=1).sort_values().index[0]

            # get high confidence FA objs
            ds.associate()
            FA_ids = ds.get_FAs()
            FA_objs = ds.preds.slice(annotations=FA_ids).annotations
            FA_objs_sorted = sorted(FA_objs, key=lambda x: x.metadata["score"])
            FA_annot_id = FA_objs_sorted[-1].id

        this_FA_similarities = df_FA_TP_dists[df_FA_TP_dists.index == FA_annot_id]
        # index is TP annot id, value is similarity score with FA_annot_id
        top_K_TP = this_FA_similarities.sort_values(by=FA_annot_id, axis=1).iloc[0, :top_K]

        # Get image loader
        img_loader = il.get_image_loader("auto", ds.preds.images[0].file_name)

        # Load chips
        ann_objs = [ds.preds.get_annotation(FA_annot_id)]
        # TODO are these bboxes xywh or cxcywh?

        ann_objs.extend([ds.preds.get_annotation(ann_id) for ann_id in top_K_TP.index])
        TP_files = [ds.preds.get_image(ann.image_id).file_name for ann in ann_objs]
        TP_windows = [_pad_bbox(ann.bbox, context_padding) for ann in ann_objs]
        chips = [img_loader.load_as_numpy(f, window=box) for f, box in zip(TP_files, TP_windows, strict=False)]

        # Resize all chips to constant size (largest chip)
        max_width = max([chip.shape[0] for chip in chips])
        max_height = max([chip.shape[1] for chip in chips])
        resize = Resize((max_width, max_height))
        chips_resized = [resize(torch.tensor(chip).movedim(2, 0)) for chip in chips]

        # Visualize chips
        fig = plt.figure(figsize=figsize)
        fig.tight_layout()
        plt.suptitle("FA and its Top 3 Most Similar TPs", size=title_fontsize)
        grid = ImageGrid(fig, 111, nrows_ncols=(2, 2), axes_pad=0.3)

        for i, (ax, im) in enumerate(zip(grid, chips_resized, strict=False)):
            ax.imshow(im.movedim(0, 2))
            ax.axis("off")
            if i == 0:
                ax.set_title("FA", size=sub_fontsize)
            else:
                ax.set_title(f"TP {i}", size=sub_fontsize)

        return grid, FA_annot_id


def _pad_bbox(bbox: tp.MutableSequence[int | float], pad: float):
    """Return a padded a XYWH bbox.

    All four sides of bbox get padded by pad amount.

    Args:
        bbox: list of x, y, w, h
        pad: amount to pad on all sides of the box
    """
    resized_bbox = copy.deepcopy(bbox)
    resized_bbox[0] -= pad
    resized_bbox[1] -= pad
    resized_bbox[2] += pad * 2
    resized_bbox[3] += pad * 2
    return resized_bbox
