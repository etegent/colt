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
from colt.data.coco import Coco
from colt.data.dataset import Dataset
from colt.noising import NoisePipeline
from colt.noising.appliers import ProbabilisticNoiseApplier
from colt.noising.appliers.dists import UniformDistribution
from colt.noising.noisers import AllNoiser, BoxJitterer, CategoryNoiser, OntologicalNoiser, RollupNoiser


# TEST Sparsity Noisers
def test_AllNoiser(dummy_annot):
    """Should return (all annots, [])"""
    noise = AllNoiser()
    annots = [dummy_annot, dummy_annot]
    assert noise._do_noise(None, annots) == (annots, [])


def test_CategoryNoiser(synthetic_truth_full):
    """Should return all annots with categories 1 or 2"""
    truth = synthetic_truth_full
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    noise = CategoryNoiser(categories=[1, 2])
    drop_annots, _ = noise._do_noise(synthetic_dataset_full, truth.annotations)
    drop_cats = set([a.category_id for a in drop_annots])
    assert drop_cats == {1, 2}


# TEST Rollup to Supercategoies for all Categories
def test_RollupNoiser(synthetic_truth_full):
    """Should return annots with category_id corresponding to their supercategory"""
    truth = synthetic_truth_full
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    rollup = RollupNoiser()
    drop_annots, add_annots = rollup._do_noise(synthetic_dataset_full, truth.annotations)

    pre_swapped = [x for x in drop_annots if x.category_id == 4]
    post_swapped = [x for x in add_annots if x.category_id == 0]

    no_supercategory_test = [x for x in add_annots if x.category_id == 2]

    original_category = synthetic_dataset_full.truth.get_category(4)
    super_category = synthetic_dataset_full.truth.get_category(original_category.supercategory)
    no_super_cat = synthetic_dataset_full.truth.get_category(2)
    # test that all of the elements swap to their super category if present
    assert len(pre_swapped) == len(post_swapped)
    for annotation in post_swapped:
        assert annotation.category_id == super_category.id
    assert no_super_cat.supercategory is None
    assert len(no_supercategory_test) == 0


# TEST Rollup to Supercategoies but with no Supercats
def test_RollupNoiser_NoSuperCat(synthetic_truth_lite):
    """Should return annots with category_id corresponding to their supercategory"""
    truth = synthetic_truth_lite
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    rollup = RollupNoiser()
    drop_annots, add_annots = rollup._do_noise(synthetic_dataset_full, truth.annotations)

    assert len(drop_annots) == 0


# TEST Ontology Switch for all Categories
def test_OntologicalNoiser(synthetic_truth_full):
    """Should return annots with category_id corresponding to their supercategory"""
    truth = synthetic_truth_full
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    ont = OntologicalNoiser()
    drop_annots, add_annots = ont._do_noise(synthetic_dataset_full, truth.annotations)

    # test that elements of the same ontology were swapped with other elements in the same ontology
    pre_swapped = [x for x in drop_annots if x.category_id == 3]
    post_swapped = [x for x in add_annots if x.category_id == 0]
    assert len(pre_swapped) == len(post_swapped)
    assert pre_swapped[0].id == post_swapped[0].id
    assert synthetic_dataset_full.truth.get_category("cat-0").supercategory == "cat-1"
    assert synthetic_dataset_full.truth.get_category("cat-3").supercategory == "cat-1"


# TEST Ontology Switch to Supercategoies but no Supercategories are present
def test_OntologicalNoiser_NoSuperCat(synthetic_truth_lite):
    """Should return annots with category_id corresponding to their supercategory"""
    truth = synthetic_truth_lite
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    ont = OntologicalNoiser()
    drop_annots, add_annots = ont._do_noise(synthetic_dataset_full, truth.annotations)

    # test that all of the elements swap to something other than their existing category
    unswapped = 0
    for idx, annotation in enumerate(drop_annots):
        if annotation.category_id == add_annots[idx].category_id:
            unswapped += 1

    assert unswapped == 0
    assert len(drop_annots) == len(synthetic_dataset_full.truth.annotations)


# TEST Ontology Switch to Supercategoies where flat_ontology set to true
def test_OntologicalNoiser_FlatOntology(synthetic_truth_full):
    """Should return annots with category_id corresponding to their supercategory"""
    truth = synthetic_truth_full
    pred = Coco()
    synthetic_dataset_full = Dataset(truth, pred, association_threshold=10)

    ont = OntologicalNoiser(flat_ontology=True)
    drop_annots, add_annots = ont._do_noise(synthetic_dataset_full, truth.annotations)

    # test that all of the elements swap to something other than their existing category
    unswapped = 0
    for idx, annotation in enumerate(drop_annots):
        if annotation.category_id == add_annots[idx].category_id:
            unswapped += 1

    assert unswapped == 0
    assert len(drop_annots) == len(synthetic_dataset_full.truth.annotations)


# TEST Localization Noisers
# Currently only testing BoxJitterer.direction = "xy"
def test_BoxJitterer_constant_scale(synthetic_dataset_full):
    """Should return annots with box width and height * 0.5 and area * 0.25"""
    factor = 0.5
    jitter = BoxJitterer(do_scale=True, scale_amount=factor, seed=42)
    drop_annots, add_annots = jitter._do_noise(synthetic_dataset_full, synthetic_dataset_full.truth.annotations)

    # Ensure drop_annots * factor equal add_annots
    box_wh_drop = [(annot.bbox[2] * factor, annot.bbox[3] * factor) for annot in drop_annots]
    assert box_wh_drop == [(annot.bbox[2], annot.bbox[3]) for annot in add_annots]

    # Ensure drop_annots's areas * factor_squared equals add_annots's areas
    # TODO: BoxJitterer does not modify area..
    # area_drop = [annot.area*factor*factor for annot in drop_annots]
    # assert area_drop == [annot.area for annot in add_annots]
    # TODO: can test this by checking the entire noisy dataset, NoiseApplier + Noiser.
    # assert drop_annots == snapshot


def test_BoxJitterer_random_scale(synthetic_dataset_full, snapshot):
    """Should produce same drop and add annots with same seed."""
    jitter = BoxJitterer(do_scale=True, scale_amount=(0.5, 2), seed=42)
    drop_add_annots = jitter._do_noise(synthetic_dataset_full, synthetic_dataset_full.truth.annotations)

    # TODO: need to pair this down so the snapshot is smaller
    assert [[vars(annot) for annot in annot_list] for annot_list in drop_add_annots] == snapshot


def test_BoxJitterer_constant_shift(synthetic_dataset_full, snapshot):
    """Should return annots with box x and y - 2."""
    jitter = BoxJitterer(do_shift=True, shift_amount=-2, seed=42)
    jittered_synthetic_dataset_full = jitter._do_noise(synthetic_dataset_full, synthetic_dataset_full.truth.annotations)

    assert [[vars(annot) for annot in annot_list] for annot_list in jittered_synthetic_dataset_full] == snapshot


def test_BoxJitterer_random_shift(synthetic_dataset_full, snapshot):
    """Should produce same drop and add annots with same seed."""
    jitter = BoxJitterer(do_shift=True, scale_amount=(-25, 25), seed=42)
    drop_add_annots = jitter._do_noise(synthetic_dataset_full, synthetic_dataset_full.truth.annotations)
    # TODO: need to pair this down so the snapshot is smaller
    assert [[vars(annot) for annot in annot_list] for annot_list in drop_add_annots] == snapshot


def test_noise_pipeline(synthetic_dataset_full, snapshot):
    applier1 = ProbabilisticNoiseApplier(AllNoiser(), UniformDistribution(0.5))
    applier1.set_samples([1, 2])

    applier2 = ProbabilisticNoiseApplier(CategoryNoiser(2), UniformDistribution(0.5))
    applier2.set_samples([2, 3])

    noise_pipeline = NoisePipeline([applier1, applier2])
    result = noise_pipeline(synthetic_dataset_full)

    # Ensure that we get the right number of resultant datasets from many noisers/appliers, should be 4
    num_datasets = len(result)

    # Check that we run through all "pathways" of noising
    # Should be {(1, 2), (2, 2), (1, 3), (2, 3)}
    sample_chain = {(d["sample"][1], d["sample"][2]) for d in result}

    # Do the same thing for the noisers
    # Should be {(AllNoiser(), CategoryNoiser())}
    noiser_chain = {(d["noise"][1], d["noise"][2]) for d in result}

    assert (num_datasets, sample_chain, noiser_chain) == snapshot
