"""Experiment A: does a phishing classifier learn intent, or who wrote the email?

Training size and class balance stay fixed. Only the link between authorship and
phishing changes. Every model is tested on human and machine emails separately.
"""

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from .data import near_duplicate_groups
from .metrics import rates

TRAINING_SIZE = 716
FOLDS = 4
SEEDS = range(42, 52)  # the first seed gives the report's main table

# Training mix: (author, phishing) for each group of emails, in equal shares.
CONDITIONS = {
    "Human only": [("human", 0), ("human", 1)],
    "Machine only": [("machine", 0), ("machine", 1)],
    "Confounded": [("human", 0), ("machine", 1)],
    "Balanced": [("human", 0), ("human", 1), ("machine", 0), ("machine", 1)],
}

CLASSIFIERS: dict[str, Callable] = {
    "LR": lambda: LogisticRegression(C=1.0, max_iter=1000),
    "MNB": lambda: MultinomialNB(alpha=1.0),
}


def splits(data: pd.DataFrame, seed: int) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield (fold, train, test) with near-copies kept on the same side."""
    cells = data.author + data.phishing.astype(str)
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(folds.split(data, cells, data.group), start=1):
        yield fold, data.iloc[train], data.iloc[test]


def draw_training_set(
    pool: pd.DataFrame, condition: str, size: int, random_state: int
) -> pd.DataFrame:
    """Sample an equal number of emails from each group in a condition."""
    cells = CONDITIONS[condition]
    share = size // len(cells)
    parts = []
    for author, phishing in cells:
        available = pool[(pool.author == author) & (pool.phishing == phishing)]
        if len(available) < share:
            raise ValueError(f"{condition} needs {share} emails per group, found {len(available)}")
        parts.append(available.sample(n=share, random_state=random_state))
    return pd.concat(parts)


def predict_all(data: pd.DataFrame, seed: int, size: int = TRAINING_SIZE) -> pd.DataFrame:
    """Return one held-out prediction per email, condition and classifier."""
    if "group" not in data:
        data = data.assign(group=near_duplicate_groups(data.text))
    results = []
    for fold, pool, test in splits(data, seed):
        for condition in CONDITIONS:
            train = draw_training_set(pool, condition, size, random_state=seed + fold)
            for name, build in CLASSIFIERS.items():
                words = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000)
                model = make_pipeline(words, build()).fit(train.text, train.phishing)
                results.append(
                    test[["author", "phishing", "group"]].assign(
                        seed=seed,
                        fold=fold,
                        condition=condition,
                        model=name,
                        score=model.predict_proba(test.text)[:, 1],
                        flagged=model.predict(test.text),
                    )
                )
    return pd.concat(results, ignore_index=True)


def score(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Calculate metrics for every combination of the given columns."""
    rows = []
    for key, group in predictions.groupby(by, sort=False):
        metrics = rates(group.phishing, group.flagged)
        metrics["auroc"] = roc_auc_score(group.phishing, group.score)
        rows.append(dict(zip(by, key, strict=True)) | {"n": len(group)} | metrics)
    return pd.DataFrame(rows)


def bootstrap_intervals(
    predictions: pd.DataFrame, repeats: int = 2000, seed: int = 419
) -> pd.DataFrame:
    """95% intervals for each error rate, resampling groups of near-copies.

    They cover the choice of test emails, not the choice of training emails.
    """
    predictions = predictions.assign(
        wrong=(predictions.flagged != predictions.phishing).astype(int)
    )
    cells = ["model", "condition", "author", "phishing"]
    grouped = predictions.groupby(["group", *cells]).wrong
    wrong = grouped.sum().unstack(cells, fill_value=0)
    total = grouped.size().unstack(cells, fill_value=0)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(wrong), np.full(len(wrong), 1 / len(wrong)), size=repeats)
    samples = (weights @ wrong.to_numpy()) / (weights @ total.to_numpy())
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    summary = wrong.columns.to_frame(index=False)
    summary["error_rate"] = (wrong.sum() / total.sum()).to_numpy()
    return summary.assign(low=low, high=high)
