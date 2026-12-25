"""Compare calculated results with the values printed in the course report."""

import json
from pathlib import Path

import pandas as pd

from .experiment_b import by_setting


def compare(results: Path) -> pd.DataFrame:
    """Return every reported value next to its reproduced value."""
    report = json.loads((results / "report_values.json").read_text())
    rows = []

    def add(table: str, item: str, reported: float | None, reproduced: float, digits: int = 3):
        if reported is None:
            return
        # A printed value can differ from the exact one by half of its last digit.
        matches = abs(reported - reproduced) <= 0.5 * 10**-digits + 1e-6
        rows.append((table, item, reported, reproduced, matches))

    section = report["experiment_a"]
    folds = pd.read_csv(results / "experiment_a" / "folds.csv")
    means = folds.groupby(["model", "condition", "author"]).mean(numeric_only=True)
    for model in ("LR", "MNB"):
        for condition, values in section[model].items():
            for column, value in zip(section["columns"], values, strict=True):
                author, metric = column.split()
                found = means.loc[(model, condition, author), metric]
                add("Experiment A", f"{model}, {condition}, {column}", value, found)

    section = report["experiment_b"]
    splits = pd.read_csv(results / "experiment_b" / "splits.csv")
    default = splits[splits.budget == 0]
    means = default.groupby(["model", "condition", "target"]).mean(numeric_only=True)
    for model in ("LR", "GNB"):
        for condition, values in section[model].items():
            for column, value in zip(section["columns"], values, strict=True):
                target, metric = column.rsplit(" ", 1)
                if value is not None:
                    found = means.loc[(model, condition, target), metric]
                    add("Experiment B", f"{model}, {condition}, {column}", value, found)

    section = report["recalibration"]
    settings = by_setting(splits)
    for model in ("LR", "GNB"):
        for setting, values in section[model].items():
            for budget, value in zip(section["columns"], values, strict=True):
                found = settings.loc[(model, setting, budget), "f1"]
                item = f"{model}, {setting}, {budget} labelled per class"
                add("Recalibration", item, value, found)

    section = report["feature_shift"]
    shift = pd.read_csv(results / "experiment_b" / "feature_shift.csv", index_col="feature")
    for feature in shift.index.intersection(list(section)):
        for generator, value in zip(section["columns"], section[feature], strict=True):
            found = shift.loc[feature, generator]
            add("Feature shift", f"{feature}, {generator}", value, found, digits=2)

    return pd.DataFrame(rows, columns=["table", "item", "reported", "reproduced", "matches"])
