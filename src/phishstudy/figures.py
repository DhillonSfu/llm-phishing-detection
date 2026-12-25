"""Draw every figure from the aggregate results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from .data import GENERATORS
from .experiment_a import CONDITIONS
from .experiment_b import by_setting

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"])
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
}
TARGETS = list(GENERATORS.values())
MODEL_NAMES = {
    "LR": "Logistic regression",
    "MNB": "Multinomial naive Bayes",
    "GNB": "Gaussian naive Bayes",
}


def draw_all(results: Path, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    errors = pd.read_csv(results / "experiment_a" / "error_rates.csv")
    splits = pd.read_csv(results / "experiment_b" / "splits.csv")
    shift = pd.read_csv(results / "experiment_b" / "feature_shift.csv", index_col="feature")
    plots = {
        "design": design(),
        "shortcut": shortcut(errors),
        "training-mix": training_mix(errors),
        "transfer": transfer(splits),
        "recalibration": recalibration(splits),
        "feature-shift": feature_shift(shift),
    }
    paths = []
    for name, figure in plots.items():
        path = out / f"{name}.png"
        figure.savefig(path, dpi=180, facecolor="white", metadata={"Software": None})
        plt.close(figure)
        paths.append(path)
    return paths


def _figure(title: str, note: str, size: tuple[float, float], **grid):
    plt.rcParams.update(STYLE)
    figure, axes = plt.subplots(figsize=size, **grid)
    height = size[1]
    figure.text(0.02, 1 - 0.3 / height, title, size=15, weight="bold", va="center")
    figure.text(0.02, 1 - 0.62 / height, note, size=10.5, color=MUTED, va="center")
    return figure, axes


def design() -> plt.Figure:
    """Which emails each condition trains on."""
    figure, axes = _figure(
        "Two experiments, two different questions",
        "Blue squares are used for training. Dashed outlines are what the model is tested on.",
        (10, 6.4),
        nrows=2,
        ncols=4,
        height_ratios=[1.6, 1],
    )
    figure.subplots_adjust(left=0.11, right=0.98, top=0.76, bottom=0.05, hspace=0.75, wspace=0.18)

    def cell(axis, x, y, used, tested, label="", size=11):
        axis.add_patch(Rectangle((x, y), 0.95, 0.94, fc=BLUE if used else "#f1f1f1", lw=0))
        if tested:
            box = Rectangle((x + 0.05, y + 0.05), 0.84, 0.84, fc="none", ls="--", lw=1.4)
            box.set_edgecolor("white" if used else MUTED)
            axis.add_patch(box)
        axis.text(x + 0.47, y + 0.47, label, ha="center", va="center", color="white", size=size)

    for axis, (name, used) in zip(axes[0], CONDITIONS.items(), strict=True):
        for row, author in enumerate(("machine", "human")):
            for column in (0, 1):
                share = str(716 // len(used)) if (author, column) in used else ""
                cell(axis, column, row, bool(share), True, share)
        axis.set(xlim=(0, 2), ylim=(0, 2), xticks=[0.47, 1.47], yticks=[0.47, 1.47], title=name)
        axis.set_xticklabels(["Legitimate", "Phishing"])
        axis.set_yticklabels(["Machine", "Human"] if axis is axes[0, 0] else [])
    settings = {
        "Target included": [0, 3],
        "One other": [0, 1],
        "Two others pooled": [0, 1, 2],
    }
    for axis, (name, used) in zip(axes[1], settings.items(), strict=False):
        for column in range(4):
            half = name.startswith("Two") and column > 0
            share = ("621" if half else "1,242") if column in used else ""
            cell(axis, column, 0, column in used, column in (0, 3), share, size=8.5)
        axis.set(xlim=(0, 4), ylim=(0, 1), yticks=[], title=name)
        axis.set_xticks([0.47, 1.47, 2.47, 3.47], ["Human", "GPT", "Deep\nSeek", "Llama"], size=9)
    axes[1, 3].axis("off")
    axes[1, 3].text(
        0, 0.5, "Shown with Llama as the\ntarget. GPT and DeepSeek\nare each the target too.",
        color=MUTED, size=9.5, va="center",
    )  # fmt: skip
    for axis in axes.flat:
        axis.spines[:].set_visible(False)
    figure.text(0.02, 0.845, "A  Phishing or legitimate?", size=12, color=BLUE, weight="bold")
    figure.text(0.02, 0.325, "B  Human or machine? (all phishing)", size=12, color=BLUE,
                weight="bold")  # fmt: skip
    return figure


def shortcut(errors: pd.DataFrame) -> plt.Figure:
    """The main finding: error rates for confounded and balanced training."""
    figure, axes = _figure(
        "Changing only the training mix removes two opposite failures",
        "Logistic regression trained on 716 emails either way. Lines are 95% intervals.",
        (10, 4.3),
        ncols=2,
        sharex=True,
        sharey=True,
    )
    figure.subplots_adjust(left=0.14, right=0.97, top=0.7, bottom=0.2, wspace=0.12)
    rows = errors[errors.model == "LR"].set_index(["condition", "author", "phishing"])
    titles = ("Legitimate email wrongly flagged", "Phishing email missed")
    for axis, phishing, title in zip(axes, (0, 1), titles, strict=True):
        for y, author in ((1, "machine"), (0, "human")):
            for offset, name, color in ((0.2, "Confounded", ORANGE), (-0.2, "Balanced", BLUE)):
                row = rows.loc[(name, author, phishing)] * 100
                axis.barh(y + offset, row.error_rate, 0.34, color=color, label=name)
                axis.plot([row.low, row.high], [y + offset] * 2, color=INK, lw=1.3)
                end = max(row.high, row.error_rate) + 1.5
                label = f"{row.error_rate:.1f}%"
                axis.text(end, y + offset, label, va="center", weight="bold")
        axis.set(xlim=(0, 118), yticks=[0, 1], xticks=range(0, 101, 25), title=title)
        axis.set_yticklabels(["Written by\nhumans", "Written by\nmachines"])
        axis.xaxis.set_major_formatter("{x:.0f}%")
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    names = [f"{labels[0]} (human = legitimate, machine = phishing)", f"{labels[1]} (every mix)"]
    figure.legend(handles[:2], names, loc="lower left", bbox_to_anchor=(0.13, 0), ncols=2)
    return figure


def training_mix(errors: pd.DataFrame) -> plt.Figure:
    """Error rates for every condition and both classifiers."""
    figure, axes = _figure(
        "Only the balanced mix works on all four kinds of email",
        "Share of held-out emails classified wrongly. Darker is worse.",
        (10, 4.6),
        ncols=2,
        sharey=True,
    )
    figure.subplots_adjust(left=0.14, right=0.98, top=0.72, bottom=0.17, wspace=0.06)
    columns = [("human", 0), ("machine", 0), ("human", 1), ("machine", 1)]
    names = ["Human\nlegitimate", "Machine\nlegitimate", "Human\nphishing", "Machine\nphishing"]
    for axis, model in zip(axes, ("LR", "MNB"), strict=True):
        table = errors[errors.model == model].pivot(
            index="condition", columns=["author", "phishing"], values="error_rate"
        )
        values = table.loc[list(CONDITIONS), columns].to_numpy() * 100
        _heatmap(axis, values, "{:.1f}%", list(CONDITIONS), names, 0, 100)
        axis.set_title(MODEL_NAMES[model])
    return figure


def transfer(splits: pd.DataFrame) -> plt.Figure:
    """F1 falls on an unseen generator while AUROC stays high."""
    figure, axes = _figure(
        "An unseen generator hurts F1 far more than ranking",
        "Mean of five splits at the default threshold. All four panels share one colour scale.",
        (10, 7.4),
        nrows=2,
        ncols=2,
        sharex=True,
        sharey=True,
    )
    figure.subplots_adjust(left=0.2, right=0.98, top=0.83, bottom=0.07, hspace=0.25, wspace=0.05)
    order = ["Target represented", *[f"{name} only" for name in TARGETS], "Other two pooled"]
    default = splits[splits.budget == 0]
    for row, model in zip(axes, ("LR", "GNB"), strict=True):
        for axis, metric, label in zip(row, ("f1", "auroc"), ("F1", "AUROC"), strict=True):
            table = default[default.model == model].pivot_table(
                index="condition", columns="target", values=metric
            )
            values = table.loc[order, TARGETS].to_numpy()
            columns = [f"Tested on\n{name}" for name in TARGETS]
            _heatmap(axis, values, "{:.3f}", order, columns, 0.6, 1.0)
            axis.set_title(f"{MODEL_NAMES[model]}: {label}")
    return figure


def recalibration(splits: pd.DataFrame) -> plt.Figure:
    """How many labelled emails it takes to reset the threshold, and what it costs."""
    figure, axes = _figure(
        "Resetting the threshold wins back much of the lost F1, at a cost",
        "Only the threshold is reset. False alarms are human phishing called machine-written.",
        (10, 6.6),
        nrows=2,
        ncols=2,
        sharex=True,
        sharey="row",
    )
    figure.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.15, hspace=0.32, wspace=0.08)
    means = by_setting(splits)
    budgets = sorted(splits.budget.unique())
    positions = np.arange(len(budgets))
    labels = {"f1": "F1", "fpr": "false alarms"}
    for column, model in enumerate(("LR", "GNB")):
        for row, (metric, label) in enumerate(labels.items()):
            axis = axes[row, column]
            scale = 100 if metric == "fpr" else 1
            for setting, color in (("Single source", ORANGE), ("Pooled", BLUE)):
                values = means.loc[(model, setting), metric].reindex(budgets) * scale
                axis.plot(positions, values, "-o", color=color, lw=2, ms=8, mec="white", mew=1.5,
                          label=f"{setting} training", clip_on=False)  # fmt: skip
            reference = means.loc[(model, "Represented", 0), metric] * scale
            axis.axhline(reference, color=MUTED, lw=1.5, ls=(0, (6, 4)), label="Target in training")
            axis.set_title(f"{MODEL_NAMES[model]}: {label}", size=10.5)
            axis.grid(axis="y", color=GRID, lw=0.8)
            axis.spines[["left"]].set_visible(False)
            axis.set_xticks(positions, budgets)
    axes[0, 0].set_ylim(0.8, 1.0)
    axes[1, 0].set_ylim(0, 16)
    axes[1, 0].yaxis.set_major_formatter("{x:.0f}%")
    for axis in axes[1]:
        axis.set_xlabel("Labelled emails per class")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="lower left", bbox_to_anchor=(0.07, 0), ncols=3)
    return figure


def feature_shift(shift: pd.DataFrame) -> plt.Figure:
    """Where Llama's style differs from the other two generators."""
    names = {
        "cta_density": "Calls to action",
        "time_pressure_density": "Time pressure",
        "authority_density": "Appeals to authority",
        "mean_word_len": "Word length",
        "urgency_density": "Urgency words",
        "first_person_ratio": "First-person pronouns",
        "clause_density": "Clauses per sentence",
        "ttr": "Vocabulary variety",
    }
    figure, axis = _figure(
        "Llama's phishing is less pushy than GPT's or DeepSeek's",
        "Difference from human phishing in standard deviations. Eight of the 17 features.",
        (10, 5),
    )
    figure.subplots_adjust(left=0.21, right=0.97, top=0.82, bottom=0.2)
    rows = np.arange(len(names))[::-1]
    table = shift.loc[list(names), TARGETS]
    axis.hlines(rows, table.min(axis=1), table.max(axis=1), color=GRID, lw=3, zorder=1)
    for name, color in zip(TARGETS, (BLUE, AQUA, ORANGE), strict=True):
        axis.scatter(table[name], rows, s=95, color=color, ec="white", lw=1.5, label=name, zorder=3)
    axis.axvline(0, color=MUTED, lw=1.2, zorder=2)
    axis.text(0.02, len(names) - 0.4, "same as humans", color=MUTED, size=9.5)
    axis.set(yticks=rows, ylim=(-0.6, len(names) - 0.1), xlabel="Standard deviations")
    axis.set_yticklabels(names.values())
    axis.spines[["left"]].set_visible(False)
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    figure.legend(loc="lower left", bbox_to_anchor=(0.2, 0), ncols=3)
    return figure


def _heatmap(axis, values, text, rows, columns, low, high) -> None:
    shown = np.ma.masked_invalid(values)
    axis.pcolormesh(shown, cmap=BLUES, vmin=low, vmax=high, edgecolors="white", linewidth=2)
    for (row, column), value in np.ndenumerate(values):
        if np.isnan(value):
            axis.text(column + 0.5, row + 0.5, "–", ha="center", va="center", color=MUTED)
            continue
        dark = (value - low) / (high - low) > 0.5
        axis.text(column + 0.5, row + 0.5, text.format(value), ha="center", va="center",
                  color="white" if dark else INK)  # fmt: skip
    axis.set_xticks(np.arange(len(columns)) + 0.5, columns, size=9.5)
    axis.set_yticks(np.arange(len(rows)) + 0.5, rows)
    axis.set_ylim(len(rows), 0)
    axis.spines[:].set_visible(False)
