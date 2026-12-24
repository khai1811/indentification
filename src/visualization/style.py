"""Shared look of every chart."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from visualization.constants import DPI, GRID_COLOR, MUTED_COLOR, TEXT_COLOR


def style_axes(axes: Axes, title: str, grid_axis: str) -> None:
    """Apply a title, light grid lines and muted axis text."""
    axes.set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    axes.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED_COLOR, labelsize=9, length=0)

    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)

    axes.spines["bottom"].set_color(GRID_COLOR)


def save_figure(figure: Figure, path: Path) -> Path:
    """Write the figure to disk, creating the directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, facecolor="white")

    return path
