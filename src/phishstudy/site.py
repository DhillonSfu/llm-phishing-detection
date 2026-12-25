"""Turn the aggregate results into the data file behind the web page."""

import json
from pathlib import Path

import pandas as pd


def write_data(results: Path, site: Path) -> Path:
    """Write docs/data.js. It holds rates and averages only, never email text."""
    errors = pd.read_csv(results / "experiment_a" / "error_rates.csv")
    splits = pd.read_csv(results / "experiment_b" / "splits.csv")
    keys = ["model", "condition", "target", "budget"]
    transfer = splits.groupby(keys, sort=False)[["f1", "recall", "fpr", "auroc"]].mean()
    content = {
        "errors": errors.round(6).to_dict("records"),
        "transfer": transfer.reset_index().round(6).to_dict("records"),
    }
    path = site / "data.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("window.STUDY = " + json.dumps(content, separators=(",", ":")) + ";\n")
    return path
