import numpy as np
import pytest

from src.evaluation.independent import aggregate, classify, measure


def test_policy_persistence_and_severity():
    scores = [.99, .2, .99, .99, .99, .1, 1.]
    assert classify(scores).tolist() == [False, False, False, False, True, False, True]
    assert classify(scores, True).tolist() == [False, False, False, True, True, False, True]
    for stop in range(1, len(scores)):
        assert np.array_equal(classify(scores, True)[:stop], classify(scores[:stop], True))


@pytest.mark.parametrize("bad", [[], [float("nan")], [-1], [2], [[.3]]])
def test_invalid_scores(bad):
    with pytest.raises(ValueError):
        classify(bad)


def test_ties_and_event_boundaries():
    row = measure([1,1,0,0,0,1], [.5]*6, [0,1,0,1,0,0])
    assert row["roc_auc"] == .5
    assert row["detected"] == 1 and row["events"] == 2
    assert row["alerts"] == 2 and row["false_alerts"] == 1
    assert aggregate([row, row])["total"]["event_recall"] == .5


def test_unlabelled_window_rejected():
    with pytest.raises(ValueError):
        measure([0,0], [.2,.3], [0,0])
