import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from phishstudy.metrics import best_f1_threshold, evaluate, rates


def test_rates_match_a_worked_example():
    # 4 phishing (3 caught) and 6 legitimate (2 flagged)
    labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    flagged = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]
    assert rates(labels, flagged) == pytest.approx(
        {"recall": 3 / 4, "precision": 3 / 5, "fpr": 2 / 6, "f1": 6 / 9}
    )


def test_rates_agree_with_scikit_learn():
    rng = np.random.default_rng(1)
    labels, flagged = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    found = rates(labels, flagged)
    assert found["f1"] == pytest.approx(f1_score(labels, flagged))
    assert found["precision"] == pytest.approx(precision_score(labels, flagged))
    assert found["recall"] == pytest.approx(recall_score(labels, flagged))


def test_flagging_nothing_scores_zero_without_an_error():
    assert rates([1, 0], [0, 0]) == {"f1": 0, "recall": 0, "precision": 0, "fpr": 0}


@pytest.mark.parametrize("labels, flagged", [([1, 1], [1, 0]), ([1, 0, 1], [1, 0])])
def test_rates_reject_unusable_input(labels, flagged):
    with pytest.raises(ValueError):
        rates(labels, flagged)


def test_moving_the_threshold_changes_f1_but_not_auroc():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4])  # perfect ranking, all below 0.5
    default = evaluate(labels, scores)
    reset = evaluate(labels, scores, best_f1_threshold(labels, scores))
    assert (default["f1"], reset["f1"]) == (0, 1)
    assert default["auroc"] == reset["auroc"] == 1
