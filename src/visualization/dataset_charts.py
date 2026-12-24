"""Charts describing a dataset."""

from collections import Counter
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dataset import Dataset, read_boxes
from visualization.constants import MAX_CLASSES, PRIMARY_COLOR, TEXT_COLOR
from visualization.style import save_figure, style_axes


def plot_class_counts(dataset: Dataset, path: Path) -> Path:
    """Draw the number of objects per class, one panel per split."""
    counts = {
        split: Counter(box.class_id for image in images for box in read_boxes(image))
        for split, images in dataset.splits.items()
    }
    total = sum(counts.values(), Counter())

    # Rank by total so every panel keeps the same class order.
    ranked = sorted(dataset.names, key=lambda class_id: -total[class_id])
    shown, hidden = ranked[:MAX_CLASSES], ranked[MAX_CLASSES:]
    labels = [dataset.names[class_id] for class_id in shown]

    if hidden:
        labels.append(f"{len(hidden)} class khác")

    figure = Figure(figsize=(4.5 * len(counts), 1.6 + 0.32 * max(len(labels), 4)), layout="constrained")
    panels = figure.subplots(1, len(counts), sharey=True, squeeze=False)[0]

    for axes, (split, count) in zip(panels, counts.items(), strict=True):
        values = [count[class_id] for class_id in shown]

        if hidden:
            values.append(sum(count[class_id] for class_id in hidden))

        bars = axes.barh(labels, values, height=0.6, color=PRIMARY_COLOR)
        axes.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=9, color=TEXT_COLOR)
        axes.margins(x=0.18)
        axes.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        style_axes(axes, f"{split} ({len(dataset.splits[split]):,} ảnh)", grid_axis="x")

    # Reserve at least four rows so a few classes do not become oversized bars.
    panels[0].set_ylim(max(len(labels), 4) - 0.5, -0.5)
    figure.suptitle("Số đối tượng theo class", x=0.01, ha="left", fontsize=13, color=TEXT_COLOR)

    return save_figure(figure, path)
