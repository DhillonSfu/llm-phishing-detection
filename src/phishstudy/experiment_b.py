"""Experiment B: can an authorship classifier handle an unseen generator?

Every email is phishing. The classifier separates human from machine writing using
17 style features. Each target generator has one test set shared by all conditions.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, GENERATORS
from .metrics import best_f1_threshold, evaluate

TRAINING_SIZE = 1242  # per class
SEEDS = range(42, 47)
BUDGETS = (25, 50, 100, 200)  # labelled emails per class used to reset the threshold
REPRESENTED = "Target represented"
POOLED = "Other two pooled"

CLASSIFIERS: dict[str, Callable] = {
    "LR": lambda: LogisticRegression(C=1.0, max_iter=1000),
    "GNB": GaussianNB,
}


def split(
    emails: pd.DataFrame, strata: str, seed: int, group: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 25%. With group=True, near-copies stay on the same side."""
    if not group:
        return train_test_split(emails, test_size=0.25, random_state=seed, stratify=emails[strata])
    folds = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    train, test = next(folds.split(emails, emails[strata], emails.group))
    return emails.iloc[train], emails.iloc[test]


def run_split(
    data: pd.DataFrame,
    seed: int,
    size: int = TRAINING_SIZE,
    budgets: tuple[int, ...] = BUDGETS,
    group: bool = False,
) -> pd.DataFrame:
    """Evaluate every target, training condition and classifier for one split."""
    human_pool, human_test = split(data[data.machine == 0], "source", seed, group)
    human_train = human_pool.sample(n=size, random_state=seed)
    # Human emails for resetting the threshold are never used to fit a model.
    human_spare = human_pool.drop(human_train.index)
    pools, tests = {}, {}
    for generator in GENERATORS:
        emails = data[data.source == generator]
        pools[generator], tests[generator] = split(emails, "category", seed, group)

    rows = []
    for target, target_name in GENERATORS.items():
        others = [generator for generator in GENERATORS if generator != target]
        humans = human_test.sample(n=len(tests[target]), random_state=seed)
        test = pd.concat([tests[target], humans])
        conditions = {REPRESENTED: pools[target].sample(n=size, random_state=seed)}
        for other in others:
            sample = pools[other].sample(n=size, random_state=seed)
            conditions[f"{GENERATORS[other]} only"] = sample
        conditions[POOLED] = pd.concat(
            [pools[other].sample(n=size // 2, random_state=seed) for other in others]
        )
        for condition, machine_train in conditions.items():
            train = pd.concat([human_train, machine_train])
            for name, build in CLASSIFIERS.items():
                model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), build())
                model.fit(train[FEATURES], train.machine)
                scores = model.predict_proba(test[FEATURES])[:, 1]
                key = {"seed": seed, "target": target_name, "condition": condition, "model": name}
                rows.append(key | {"budget": 0} | evaluate(test.machine, scores))
                if condition == REPRESENTED:
                    continue
                for budget in budgets:
                    labelled = pd.concat(
                        [
                            pools[target].sample(n=budget, random_state=seed + budget),
                            human_spare.sample(n=budget, random_state=seed + budget),
                        ]
                    )
                    labelled_scores = model.predict_proba(labelled[FEATURES])[:, 1]
                    threshold = best_f1_threshold(labelled.machine, labelled_scores)
                    metrics = evaluate(test.machine, scores, threshold)
                    rows.append(key | {"budget": budget} | metrics)
    return pd.DataFrame(rows)


def by_setting(results: pd.DataFrame) -> pd.DataFrame:
    """Average metrics over targets and splits for each kind of training data."""
    setting = np.select(
        [results.condition == REPRESENTED, results.condition == POOLED],
        ["Represented", "Pooled"],
        default="Single source",
    )
    metrics = ["f1", "recall", "fpr", "auroc"]
    return results.assign(setting=setting).groupby(["model", "setting", "budget"])[metrics].mean()


def feature_shift(data: pd.DataFrame) -> pd.DataFrame:
    """Mean difference from human phishing, in standard deviations of the whole corpus."""
    human = data.loc[data.machine == 0, FEATURES].mean()
    shift = {
        name: (data.loc[data.source == generator, FEATURES].mean() - human) / data[FEATURES].std()
        for generator, name in GENERATORS.items()
    }
    return pd.DataFrame(shift).rename_axis("feature").reset_index()
