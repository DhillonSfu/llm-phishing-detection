"""Command line: download the data, run the experiments, check and draw the results."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from . import data, experiment_a, experiment_b, figures, site, verify

log = logging.getLogger("phishstudy")


def save(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
    log.info("Wrote %s (%d rows)", path, len(table))


def save_counts(results: Path, name: str, counts: dict) -> None:
    """Record dataset sizes, keeping what the other experiment recorded."""
    path = results / "dataset_counts.json"
    recorded = json.loads(path.read_text()) if path.exists() else {}
    recorded[name] = {str(key): int(value) for key, value in counts.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")


def download(args: argparse.Namespace) -> None:
    for name, archive in (("greco", args.greco_zip), ("gutierrez", args.gutierrez_zip)):
        data.prepare(name, args.data, archive)
        log.info("%s: checksum matches, files are ready", name)


def run_a(args: argparse.Namespace) -> None:
    emails = data.load_greco(args.data)
    emails["group"] = data.near_duplicate_groups(emails.text)
    kind = emails.author + " " + emails.phishing.map({0: "legitimate", 1: "phishing"})
    save_counts(args.results, "greco", kind.value_counts())
    out = args.results / "experiment_a"
    seeds = []
    for seed in experiment_a.SEEDS:
        log.info("Experiment A, seed %d", seed)
        predictions = experiment_a.predict_all(emails, seed)
        seeds.append(experiment_a.score(predictions, ["seed", "model", "condition", "author"]))
        if seed == experiment_a.SEEDS[0]:
            keys = ["fold", "model", "condition", "author"]
            save(experiment_a.score(predictions, keys), out / "folds.csv")
            save(experiment_a.bootstrap_intervals(predictions), out / "error_rates.csv")
    save(pd.concat(seeds), out / "seeds.csv")


def run_b(args: argparse.Namespace) -> None:
    emails = data.load_gutierrez(args.data)
    kind = emails.source.map(data.GENERATORS).fillna("Human")
    save_counts(args.results, "gutierrez", kind.value_counts())
    out = args.results / "experiment_b"
    save(experiment_b.feature_shift(emails), out / "feature_shift.csv")
    splits = []
    for seed in experiment_b.SEEDS:
        log.info("Experiment B, seed %d", seed)
        splits.append(experiment_b.run_split(emails, seed))
    save(pd.concat(splits), out / "splits.csv")

    # Added after the course: do near-copies shared by training and test change the result?
    emails["group"] = data.near_duplicate_groups(emails.text)
    checks = []
    for group in (False, True):
        for seed in experiment_b.SEEDS:
            log.info("Near-copy check, grouped=%s, seed %d", group, seed)
            split = experiment_b.run_split(emails, seed, size=1200, budgets=(100,), group=group)
            checks.append(split.assign(grouped=group))
    tables = [
        experiment_b.by_setting(part).reset_index().assign(grouped=group)
        for group, part in pd.concat(checks).groupby("grouped")
    ]
    save(pd.concat(tables), out / "near_copy_check.csv")


def check(args: argparse.Namespace) -> None:
    table = verify.compare(args.results)
    for name, group in table.groupby("table", sort=False):
        largest = (group.reported - group.reproduced).abs().max()
        print(f"{name:14} {group.matches.sum():3}/{len(group)} match  largest gap {largest:.5f}")
    wrong = table[~table.matches]
    if len(wrong):
        print(wrong.to_string(index=False))
        sys.exit(1)


def draw(args: argparse.Namespace) -> None:
    for path in figures.draw_all(args.results, args.figures):
        log.info("Drew %s", path)
    log.info("Wrote %s", site.write_data(args.results, args.site))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="phishstudy", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="dataset folder")
    parser.add_argument("--results", type=Path, default=Path("results"), help="results folder")
    commands = parser.add_subparsers(required=True, metavar="command")
    command = commands.add_parser("download", help="download both datasets and check them")
    command.add_argument("--greco-zip", type=Path, help="use this archive instead of downloading")
    command.add_argument("--gutierrez-zip", type=Path, help="use this archive instead")
    command.set_defaults(run=download)
    commands.add_parser("run-a", help="authorship shortcut").set_defaults(run=run_a)
    commands.add_parser("run-b", help="unseen generators").set_defaults(run=run_b)
    commands.add_parser("verify", help="compare with the report").set_defaults(run=check)
    command = commands.add_parser("figures", help="draw the figures and update the web page")
    command.add_argument("--figures", type=Path, default=Path("docs/figures"))
    command.add_argument("--site", type=Path, default=Path("docs"))
    command.set_defaults(run=draw)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        args.run(args)
    except data.DatasetError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
