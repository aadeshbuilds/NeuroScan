import numpy as np
import pytest
from src.evaluation.metrics import region_masks, dice_binary, case_metrics


def mask(n, idx):
    m = np.zeros(n, dtype=bool)
    m[list(idx)] = True
    return m


def test_identical_masks_give_one():
    m = mask(10, [1, 2, 3])
    assert dice_binary(m, m) == 1.0


def test_disjoint_masks_give_zero():
    assert dice_binary(mask(10, [0, 1]), mask(10, [5, 6])) == 0.0


def test_half_overlap_gives_half():
    assert dice_binary(mask(8, [0, 1, 2, 3]), mask(8, [2, 3, 4, 5])) == pytest.approx(0.5)


def test_both_empty_gives_one():
    assert dice_binary(mask(5, []), mask(5, [])) == 1.0


def test_truth_empty_prediction_not_gives_zero():
    assert dice_binary(mask(5, [1]), mask(5, [])) == 0.0


def test_prediction_empty_truth_not_gives_zero():
    assert dice_binary(mask(5, []), mask(5, [1])) == 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        dice_binary(mask(5, [1]), mask(6, [1]))


def test_non_boolean_input_raises():
    with pytest.raises(TypeError):
        dice_binary(np.array([0, 1, 2]), np.array([0, 1, 2]))


def test_region_masks_values_and_nesting():
    m = region_masks(np.array([0, 1, 2, 3]))
    assert m["WT"].tolist() == [False, True, True, True]
    assert m["TC"].tolist() == [False, True, False, True]
    assert m["ET"].tolist() == [False, False, False, True]
    assert (m["ET"] <= m["TC"]).all() and (m["TC"] <= m["WT"]).all()


def test_perfect_prediction_all_ones():
    lab = np.array([0, 1, 2, 3, 3, 0])
    r = case_metrics(lab, lab)
    assert all(r[f"dice_{k}"] == 1.0 for k in ("WT", "TC", "ET"))
    assert not any(r[f"gt_empty_{k}"] for k in ("WT", "TC", "ET"))


def test_all_background_prediction_scores_zero():
    lab = np.array([0, 1, 2, 3, 3, 0])
    r = case_metrics(np.zeros_like(lab), lab)
    assert all(r[f"dice_{k}"] == 0.0 for k in ("WT", "TC", "ET"))


def test_no_enhancing_in_truth_and_prediction_scores_one_and_is_flagged():
    lab = np.array([0, 1, 2])
    r = case_metrics(lab, lab)
    assert r["dice_ET"] == 1.0 and r["gt_empty_ET"] is True


def test_false_enhancing_when_truth_has_none_scores_zero():
    r = case_metrics(np.array([0, 1, 3]), np.array([0, 1, 2]))
    assert r["dice_ET"] == 0.0 and r["gt_empty_ET"] is True
