import pandas as pd
import pytest

from phishstudy import experiment_a, experiment_b
from phishstudy.data import near_duplicate_groups


@pytest.fixture
def grouped(emails):
    return emails.assign(group=near_duplicate_groups(emails.text))


def test_a_training_and_test_never_share_near_copies(grouped):
    tested = []
    for _, train, test in experiment_a.splits(grouped, seed=42):
        assert not set(train.group) & set(test.group)
        tested += test.index.tolist()
    assert sorted(tested) == grouped.index.tolist()  # every email is tested once


@pytest.mark.parametrize("condition", experiment_a.CONDITIONS)
def test_a_conditions_have_equal_size_and_class_balance(grouped, condition):
    train = experiment_a.draw_training_set(grouped, condition, size=80, random_state=1)
    assert len(train) == 80
    assert train.phishing.mean() == 0.5
    pairs = set(zip(train.author, train.phishing, strict=True))
    assert pairs == set(experiment_a.CONDITIONS[condition])


def test_a_too_few_emails_is_reported(grouped):
    with pytest.raises(ValueError, match="needs 100"):
        experiment_a.draw_training_set(grouped, "Confounded", size=200, random_state=1)


def test_a_finds_a_shortcut_planted_in_synthetic_data(grouped):
    predictions = experiment_a.predict_all(grouped, seed=42, size=56)
    scores = experiment_a.score(predictions, ["model", "condition", "author"])
    fpr = scores.set_index(["model", "condition", "author"]).fpr
    assert fpr["LR", "Confounded", "machine"] > fpr["LR", "Balanced", "machine"] + 0.3


def test_a_is_repeatable_and_intervals_contain_the_estimate(grouped):
    first = experiment_a.predict_all(grouped, seed=42, size=56)
    pd.testing.assert_frame_equal(first, experiment_a.predict_all(grouped, seed=42, size=56))
    intervals = experiment_a.bootstrap_intervals(first, repeats=200)
    assert len(intervals) == 2 * 4 * 2 * 2
    assert (intervals.low <= intervals.error_rate).all()
    assert (intervals.error_rate <= intervals.high).all()


@pytest.mark.parametrize("group", [False, True])
def test_b_covers_every_condition_and_keeps_auroc_fixed(features, group):
    features["group"] = range(len(features))
    results = experiment_b.run_split(features, seed=42, size=40, budgets=(5,), group=group)
    # 3 targets x 2 models x (1 represented + 3 transfer conditions x 2 budgets)
    assert len(results) == 3 * 2 * 7
    keys = ["target", "condition", "model"]
    assert results.groupby(keys).auroc.nunique().eq(1).all()
    for row in results.itertuples():
        assert row.condition != f"{row.target} only"  # the target is never a transfer source


def test_b_grouped_split_separates_near_copies(features):
    features["group"] = [number // 4 for number in range(len(features))]
    human = features[features.machine == 0]
    train, test = experiment_b.split(human, "source", seed=1, group=True)
    assert not set(train.group) & set(test.group)
    assert len(train) + len(test) == len(human)


def test_b_feature_shift_is_measured_from_human_writing(features):
    shift = experiment_b.feature_shift(features).set_index("feature")
    assert (shift > 0.5).all().all()  # the fixture shifts every generator upwards
