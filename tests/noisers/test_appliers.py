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
from colt.association import agglomerative_clustering
from colt.noising.appliers import ProbabilisticNoiseApplier, by_cluster
from colt.noising.appliers.dists import BetaDistribution, UniformDistribution
from colt.noising.noisers import AllNoiser


def test_cluster_applier(synthetic_dataset_full, snapshot):
    applier = ProbabilisticNoiseApplier(
        [AllNoiser()],
        UniformDistribution(0.1),
        by=by_cluster(agglomerative_clustering(distance_threshold=100)),
    )
    applier._set_sample(1)
    applier.param = (0.1,)
    result_synthetic_dataset_full = AllNoiser()(
        synthetic_dataset_full, applier._by_fn(synthetic_dataset_full, False, applier._sample)
    )

    all_truth_ids = [ann.id for ann in synthetic_dataset_full.truth.annotations]
    kept_truth_ids = [ann.id for ann in result_synthetic_dataset_full.truth.annotations]

    noised_truth_ids = set(all_truth_ids).difference(kept_truth_ids)

    assert noised_truth_ids == snapshot


def test_intra_thing(synthetic_dataset_lite):
    n = AllNoiser()
    applier = ProbabilisticNoiseApplier([n], BetaDistribution(2, 2), per_entity=True)
    applier._set_sample(1)
    applier.param = (2.0, 2.0)

    anns = synthetic_dataset_lite.truth.get_annotations_by_image(synthetic_dataset_lite.truth.images[0])
    thing_anns = applier._sample(anns)
    # With a Beta(2, 2), there is a 97.2% chance this passes
    assert (0.9 * len(anns)) >= len(thing_anns)
