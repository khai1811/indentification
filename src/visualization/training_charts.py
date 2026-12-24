"""Charts describing a training run."""

import csv
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from visualization.constants import MUTED_COLOR, PRIMARY_COLOR, SECONDARY_COLOR, TEXT_COLOR
from visualization.style import save_figure, style_axes


def plot_training(run_dir: Path, path: Path) -> Path:
    """Draw losses in the first row and validation metrics in the second."""
    history = read_history(run_dir / "results.csv")
    losses = [name.removeprefix("train/") for name in history if name.startswith("train/")]
    metrics = [name for name in history if name.startswith("metrics/")]

    columns = max(len(losses), len(metrics))
    figure = Figure(figsize=(3.6 * columns, 6), layout="constrained")
    panels = figure.subplots(2, columns, squeeze=False)

    for axes, loss in zip(panels[0], losses, strict=False):
        plot_loss(axes, history, loss)

    for axes, metric in zip(panels[1], metrics, strict=False):
        plot_metric(axes, history, metric)

    for axes in [*panels[0][len(losses) :], *panels[1][len(metrics) :]]:
        axes.set_visible(False)

    figure.suptitle(f"Quá trình train: {run_dir.name}", x=0.01, ha="left", fontsize=13, color=TEXT_COLOR)

    return save_figure(figure, path)


def read_history(path: Path) -> dict[str, list[float]]:
    """Read results.csv written by Ultralytics as one list per column."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {path}, hãy kiểm tra lại --run")

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, skipinitialspace=True))

    if not rows:
        raise ValueError(f"{path} chưa có epoch nào")

    return {name.strip(): [float(row[name]) for row in rows] for name in rows[0]}


def plot_loss(axes: Axes, history: dict[str, list[float]], loss: str) -> None:
    """Draw the train and val curves of one loss."""
    for split, color in (("train", PRIMARY_COLOR), ("val", SECONDARY_COLOR)):
        values = history.get(f"{split}/{loss}")

        if values:
            plot_line(axes, history["epoch"], values, color, label=split)

    axes.legend(frameon=False, fontsize=9, labelcolor=TEXT_COLOR)
    style_axes(axes, loss, grid_axis="y")


def plot_metric(axes: Axes, history: dict[str, list[float]], metric: str) -> None:
    """Draw one validation metric and mark its best epoch."""
    epochs, values = history["epoch"], history[metric]
    plot_line(axes, epochs, values, PRIMARY_COLOR)

    best = max(range(len(values)), key=values.__getitem__)
    title = metric.removeprefix("metrics/").removesuffix("(B)")

    if values[best] > 0:
        axes.plot(epochs[best], values[best], "o", color=PRIMARY_COLOR, markersize=8, markeredgecolor="white")
        title += f": cao nhất {values[best]:.3f} (epoch {epochs[best]:.0f})"

    axes.set_ylim(bottom=0, top=values[best] * 1.15 or 1)
    style_axes(axes, title, grid_axis="y")


def plot_line(axes: Axes, epochs: list[float], values: list[float], color: str, label: str | None = None) -> None:
    """Draw a curve over epochs; a single epoch is shown as a dot."""
    marker = "o" if len(epochs) == 1 else None
    axes.plot(epochs, values, color=color, linewidth=2, marker=marker, label=label)

    axes.set_xlabel("epoch", fontsize=9, color=MUTED_COLOR)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
