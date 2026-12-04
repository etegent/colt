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

# consider any warnings as errors so we can ensure we aren't setting off any warnings
pytestmark = pytest.mark.filterwarnings("error")


def test_slice_methods_with_np(synthetic_dataset_lite):
    np = pytest.importorskip("numpy")

    # slice()
    new_ds = synthetic_dataset_lite.slice(truth_ids=np.array([]), pred_ids=np.array([]))
    assert len(new_ds.truth.annotations) == 0
    assert len(new_ds.preds.annotations) == 0

    new_ds = synthetic_dataset_lite.slice(truth_ids=np.array([1, 2, 3]), pred_ids=np.array([1, 2, 3, 4]))
    assert len(new_ds.truth.annotations) == 3
    assert len(new_ds.preds.annotations) == 4

    # remove_slice()
    new_ds = synthetic_dataset_lite.remove_slice(truth_ids=np.array([]), pred_ids=np.array([]))
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50

    new_ds = synthetic_dataset_lite.remove_slice(truth_ids=np.array([1, 2, 3]), pred_ids=np.array([1, 2, 3, 4]))
    assert len(new_ds.truth.annotations) == 47
    assert len(new_ds.preds.annotations) == 46

    # add_slice()
    new_ds = synthetic_dataset_lite.add_slice(truth_anns=np.array([]), pred_anns=np.array([]))
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50


def test_slice(synthetic_dataset_lite):
    # test take only this slice of ids
    new_ds = synthetic_dataset_lite.slice(truth_ids=[1, 2, 3], pred_ids=[1, 2, 3, 4])
    assert len(new_ds.truth.annotations) == 3
    assert len(new_ds.preds.annotations) == 4

    # provide None does nothing
    new_ds = synthetic_dataset_lite.slice(truth_ids=None, pred_ids=None)
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50

    # provide empty lists returns empty lists
    new_ds = synthetic_dataset_lite.slice(truth_ids=[], pred_ids=[])
    assert len(new_ds.truth.annotations) == 0
    assert len(new_ds.preds.annotations) == 0


def test_remove_slice(synthetic_dataset_lite):
    # test remove slice of ids
    new_ds = synthetic_dataset_lite.remove_slice(truth_ids=[1, 2, 3], pred_ids=[1, 2, 3, 4])
    assert len(new_ds.truth.annotations) == 47
    assert len(new_ds.preds.annotations) == 46

    # provide None does nothing
    new_ds = synthetic_dataset_lite.remove_slice(truth_ids=None, pred_ids=None)
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50

    # provide empty lists does nothing
    new_ds = synthetic_dataset_lite.remove_slice(truth_ids=[], pred_ids=[])
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50


def test_add_slice(synthetic_dataset_lite, dummy_annot):
    # test add list of dummy annotations
    new_ds = synthetic_dataset_lite.add_slice(truth_anns=[dummy_annot], pred_anns=[dummy_annot, dummy_annot])
    assert len(new_ds.truth.annotations) == 51
    assert len(new_ds.preds.annotations) == 52

    # provide None does nothing
    new_ds = synthetic_dataset_lite.add_slice(truth_anns=None, pred_anns=None)
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50

    # provide empty lists does nothing
    new_ds = synthetic_dataset_lite.add_slice(truth_anns=[], pred_anns=[])
    assert len(new_ds.truth.annotations) == 50
    assert len(new_ds.preds.annotations) == 50
