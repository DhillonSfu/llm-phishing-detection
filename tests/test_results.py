"""Checks on the published aggregate results. They need no dataset."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from phishstudy import cli, figures, site
from phishstudy.verify import compare

RESULTS = Path(__file__).parents[1] / "results"


def test_published_results_match_the_report():
    table = compare(RESULTS)
    assert len(table) == 144
    assert table.matches.all(), table[~table.matches].to_string()


def test_a_changed_result_is_caught(tmp_path):
    shutil.copytree(RESULTS, tmp_path / "results")
    path = tmp_path / "results" / "experiment_a" / "folds.csv"
    folds = pd.read_csv(path)
    folds["fpr"] += 0.01
    folds.to_csv(path, index=False)
    assert not compare(tmp_path / "results").matches.all()


def test_no_published_file_contains_email_text():
    names = "seed fold n model condition author phishing target budget setting feature grouped"
    numbers = "f1 recall precision fpr auroc error_rate low high GPT-4.1"
    columns = {*names.split(), *numbers.split(), "DeepSeek 3.2", "Llama 3.3 70B"}
    for path in RESULTS.rglob("*.csv"):
        assert set(pd.read_csv(path)) <= columns, path


def test_figures_and_page_data_are_drawn(tmp_path):
    paths = figures.draw_all(RESULTS, tmp_path)
    assert len(paths) == 6
    assert all(path.stat().st_size > 10_000 for path in paths)
    assert site.write_data(RESULTS, tmp_path).read_text().startswith("window.STUDY = {")


def test_missing_data_exits_with_a_message(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--data", str(tmp_path), "run-a"])
    assert "phishstudy download" in capsys.readouterr().err
