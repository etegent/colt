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
from collections import defaultdict

import numpy as np

from colt.association import AssociationCriteria
from colt.data import Dataset
from colt.data.coco import CocoAnnotation

from .apply_to import ApplyToFunction, SamplerFunc


def apply_to_annotation_clusters(cluster_algorithm: AssociationCriteria) -> ApplyToFunction:
    """Perform noising by clusters of ground truth annotations.

    Args:
        cluster_algorithm: A clustering algorithm that yields distances representing
            cluster assignments.

    Returns:
        A callable to pass to a `NoiseApplier`'s `apply_to` attribute to apply noise to
            the produced clusters.
    """

    def _clusters(
        ds: Dataset,
        sample_fn: SamplerFunc[list[int]],
    ) -> list[CocoAnnotation]:
        cluster_ds = Dataset(ds.truth, ds.truth, ds.association_threshold, cluster_algorithm)
        cluster_ds.group()

        clusters: defaultdict[int, list[list[int]]] = defaultdict(list)
        used_ann_ids = set()
        for ann in cluster_ds.truth.annotations:
            if ann.id in used_ann_ids:
                continue
            # All the annotations belonging to the sampled annotation's cluster.
            ann_ids_in_cluster = cluster_ds.association_ids[np.isin(cluster_ds.association_ids, ann.id).any(axis=1)]
            ann_ids_in_cluster = cluster_ds.remove_placeholders(ann_ids_in_cluster)

            clusters[ann.image_id].append(ann_ids_in_cluster.tolist())
            used_ann_ids.update([ann for ann in ann_ids_in_cluster])

        anns = []
        for ann_clusters in clusters.values():
            # From the list of clusters (list of ann ids) in this image, choose from them.
            chosen_anns = sample_fn(ann_clusters)
            anns.extend([ann for c in chosen_anns for ann in c])

        sampled_anns = [ann for ann in ds.truth.annotations if ann.id in anns]
        return sampled_anns

    return _clusters
