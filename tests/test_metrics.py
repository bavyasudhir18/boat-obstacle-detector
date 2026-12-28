import pytest

from evaluation.metrics import average_precision

BOX = (10, 10, 50, 50)
OTHER = (100, 100, 140, 140)


def test_perfect_detection_scores_one():
    assert average_precision({"a": [(*BOX, 0.9)]}, {"a": [BOX]}) == pytest.approx(1.0)


def test_missed_object_halves_the_score():
    truth = {"a": [BOX, OTHER]}
    assert average_precision({"a": [(*BOX, 0.9)]}, truth) == pytest.approx(0.5)


def test_false_alarm_ranked_first_on_empty_frame():
    predictions = {"a": [(*BOX, 0.5)], "empty": [(*BOX, 0.9)]}
    truth = {"a": [BOX], "empty": []}
    assert average_precision(predictions, truth) == pytest.approx(0.5)


def test_duplicate_detection_is_not_counted_twice():
    predictions = {"a": [(*BOX, 0.9), (*BOX, 0.8)]}
    truth = {"a": [BOX, OTHER]}
    assert average_precision(predictions, truth) == pytest.approx(0.5)


def test_loose_box_below_half_overlap_is_wrong():
    assert average_precision({"a": [(30, 10, 70, 50, 0.9)]}, {"a": [BOX]}) == 0.0


def test_no_detections_scores_zero():
    assert average_precision({}, {"a": [BOX]}) == 0.0
