# projects/lynceus-notebooks/src/lynceus_notebooks/metrics/plots.py


from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from lynceus_notebooks.metrics.common import BEDROC_PREFIX, fraction_label

LINE_PALETTE = ("#0f766e", "#14b8a6", "#f59e0b", "#2563eb", "#7c3aed", "#e11d48")
ROUND_FIRST = "#312e81"
ROUND_MIDDLE = ("#0f766e", "#14b8a6")
ROUND_LAST = "#10b981"
RUN_LINESTYLES = ("-", "--", "-.", ":")
INK = "#0f172a"
MUTED = "#475569"
SPINE = "#cbd5e1"
GRID = "#e2e8f0"
GUIDE_TEXT = "#64748b"
BASELINE = "#94a3b8"
MIN_CURVE_FRACTION = 1e-4


@dataclass(frozen=True)
class MetricLine:
    key: str
    label: str | None = None
    color: str | None = None


@dataclass(frozen=True)
class RoundStyle:
    color: str
    linewidth: float
    alpha: float


@dataclass(frozen=True)
class _PlotContext:
    frame: pl.DataFrame
    rounds: np.ndarray
    xlabel: str
    ylim: tuple[float, float]
    min_label_gap: float


class PanelSpec(Protocol):
    @property
    def title(self) -> str: ...

    def draw(self, ax: Axes, title: str, ctx: _PlotContext) -> None: ...


@dataclass(frozen=True)
class Panel:
    title: str
    lines: Sequence[MetricLine | str]
    subtitle: str | None = None
    ylabel: str | None = None

    def draw(self, ax: Axes, title: str, ctx: _PlotContext) -> None:
        _draw_panel(
            ax,
            self,
            title,
            ctx.xlabel,
            ctx.frame,
            ctx.rounds,
            ctx.ylim,
            ctx.min_label_gap,
        )


def _figure_of(ax: Axes) -> Figure:
    figure = ax.get_figure()
    if not isinstance(figure, Figure):
        raise TypeError(f"expected a Figure, got {type(figure).__name__}")
    return figure


def fraction_lines(prefix: str, fractions: Sequence[float]) -> list[MetricLine]:
    return [
        MetricLine(
            key=f"{prefix}@{fraction_label(fraction)}",
            label=f"Top {fraction_label(fraction)}",
        )
        for fraction in fractions
    ]


def _bedroc_alpha(column: str) -> str:
    return column[len(BEDROC_PREFIX) :].strip(" ()_=")


def _bedroc_sort_key(column: str) -> float:
    try:
        return float(_bedroc_alpha(column))
    except ValueError:
        return 0.0


def bedroc_lines(results: pl.DataFrame) -> list[MetricLine]:
    columns = sorted(
        (col for col in results.columns if col.startswith(BEDROC_PREFIX)),
        key=_bedroc_sort_key,
        reverse=True,
    )
    return [
        MetricLine(
            key=column,
            label=f"α = {alpha}" if (alpha := _bedroc_alpha(column)) else column,
        )
        for column in columns
    ]


def _as_line(item: MetricLine | str) -> MetricLine:
    return item if isinstance(item, MetricLine) else MetricLine(key=item)


def _resolve_run(results: pl.DataFrame, run: str | None) -> str:
    if run is not None:
        return run
    runs = results["run"].unique().to_list()
    if len(runs) != 1:
        raise ValueError(f"multiple runs in results, pass run=...: {runs}")
    return runs[0]


def _style_axes(
    ax: Axes,
    title: str,
    xlabel: str,
    ylabel: str | None = None,
    subtitle: str | None = None,
    title_pad: float = 12.0,
) -> None:
    if subtitle is not None:
        ax.text(
            0.0,
            1.025,
            subtitle,
            transform=ax.transAxes,
            fontsize=9.5,
            color=MUTED,
            va="bottom",
            ha="left",
        )
        title_pad = 24.0

    ax.set_title(
        title, fontsize=11.5, fontweight="bold", loc="left", pad=title_pad, color=INK
    )
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED, labelpad=8)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=10, color=MUTED, labelpad=8)
    sns.despine(ax=ax)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color=GRID, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def _close(figure: Figure) -> Figure:
    plt.close(figure)
    return figure


def _spread(values: Sequence[float], min_gap: float) -> list[float]:
    order = np.argsort(values)
    placed = np.asarray(values, dtype=float)[order]
    for index in range(1, placed.size):
        placed[index] = max(placed[index], placed[index - 1] + min_gap)
    result = np.empty_like(placed)
    result[order] = placed
    return result.tolist()


def _draw_panel(
    ax: Axes,
    panel: Panel,
    panel_title: str,
    xlabel: str,
    frame: pl.DataFrame,
    rounds: np.ndarray,
    ylim: tuple[float, float],
    min_label_gap: float,
) -> None:
    lines = [_as_line(item) for item in panel.lines]
    missing = [line.key for line in lines if line.key not in frame.columns]
    if missing:
        raise KeyError(f"metrics not in results: {missing}")

    values = [frame[line.key].to_numpy() for line in lines]
    colors = [
        line.color or LINE_PALETTE[index % len(LINE_PALETTE)]
        for index, line in enumerate(lines)
    ]
    for series, color in zip(values, colors):
        ax.plot(
            rounds,
            series,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=6.0,
            markerfacecolor="white",
            markeredgewidth=2.0,
            zorder=3,
        )

    finals = [float(series[-1]) for series in values]
    label_positions = _spread(finals, min_label_gap)
    for line, color, final, y in zip(lines, colors, finals, label_positions):
        ax.annotate(
            f"{line.label or line.key} ({final:.2f})",
            xy=(rounds[-1], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            fontweight="normal",
            color=color,
        )

    _style_axes(ax, panel_title, xlabel, panel.ylabel, panel.subtitle)
    ax.set_xticks(rounds)
    pad = max(0.45, 0.035 * (rounds.max() - rounds.min()))
    ax.set_xlim(rounds.min() - pad, rounds.max() + pad)
    ax.set_ylim(*ylim)


def plot_metric_panels(
    results: pl.DataFrame,
    panels: Sequence[PanelSpec],
    run: str | None = None,
    xlabel: str = "Active Learning Round",
    title: str | None = None,
    panel_labels: bool = True,
    panel_width: float = 5.2,
    height: float = 3.8,
    wspace: float = 0.78,
    right_margin: float = 0.90,
    dpi: int = 300,
    ylim: tuple[float, float] = (0.0, 1.05),
    min_label_gap: float = 0.06,
) -> Figure:
    frame = results.filter(pl.col("run") == _resolve_run(results, run)).sort("round")
    rounds = frame["round"].to_numpy() + 1
    ctx = _PlotContext(frame, rounds, xlabel, ylim, min_label_gap)

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(panel_width * len(panels), height),
        dpi=dpi,
        squeeze=False,
        gridspec_kw={"wspace": wspace},
    )
    fig.subplots_adjust(right=right_margin)
    if title is not None:
        fig.suptitle(title, fontsize=13, fontweight="bold", color=INK, y=1.03)

    add_prefix = panel_labels and len(panels) > 1
    for index, (ax, panel) in enumerate(zip(axes[0], panels)):
        panel_title = f"{panel.title}" if add_prefix else panel.title
        panel.draw(ax, panel_title, ctx)
    return _close(fig)


def _round_colors(count: int) -> list[str]:
    if count <= 2:
        return [ROUND_FIRST, ROUND_LAST][:count]
    middle = sns.blend_palette(ROUND_MIDDLE, n_colors=count - 2)
    return [ROUND_FIRST, *(to_hex(color) for color in middle), ROUND_LAST]


def save_panels(
    fig: Figure,
    directory: str | Path,
    names: Sequence[str] | None = None,
    ext: str = "png",
    dpi: int | None = None,
    pad_inches: float = 0.1,
) -> list[Path]:
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    canvas = (
        fig.canvas if isinstance(fig.canvas, FigureCanvasAgg) else FigureCanvasAgg(fig)
    )
    canvas.draw()
    renderer = canvas.get_renderer()

    if names is not None and len(names) != len(fig.axes):
        raise ValueError(f"expected {len(fig.axes)} names, got {len(names)}")

    paths: list[Path] = []
    for index, ax in enumerate(fig.axes):
        tight_bbox = ax.get_tightbbox(renderer)
        if tight_bbox is None:
            continue
        name = names[index] if names is not None else f"panel_{index}"
        bbox = tight_bbox.transformed(fig.dpi_scale_trans.inverted()).padded(pad_inches)
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, format=ext, dpi=dpi or fig.dpi, bbox_inches=bbox)
        paths.append(path)
    return paths


def _format_sample_count(value: float, _: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{int(value)}"


BUDGET_PALETTE = ("#312e81", "#0f766e", "#f59e0b", "#e11d48")


def plot_sample_budget_comparison(
    results_by_round_size: Mapping[int, pl.DataFrame],
    metric: MetricLine | str,
    run: str | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    ylabel: str | None = None,
    log_x: bool = True,
    ylim: tuple[float, float] = (0.18, 0.58),
    dpi: int = 300,
) -> Figure:
    owns_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 4.0), dpi=dpi, layout="constrained")

    line = _as_line(metric)
    for index, (round_size, results) in enumerate(
        sorted(results_by_round_size.items())
    ):
        frame = results.filter(pl.col("run") == _resolve_run(results, run)).sort(
            "round"
        )
        if line.key not in frame.columns:
            raise KeyError(
                f"metric {line.key!r} not in results for round_size={round_size}"
            )

        samples = (frame["round"].to_numpy() + 1) * round_size
        values = frame[line.key].to_numpy()
        color = BUDGET_PALETTE[index % len(BUDGET_PALETTE)]

        ax.plot(
            samples,
            values,
            color=color,
            linewidth=2.0,
            alpha=0.9,
            marker="o",
            markersize=3.5,
            label=f"{round_size:,} / round",
            zorder=3,
        )

    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(
            FixedLocator([2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000])
        )
    else:
        ax.set_xlim(left=0)

    ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_sample_count))
    _style_axes(
        ax,
        title or (line.label or line.key),
        "Cumulative samples",
        ylabel or (line.label or line.key),
        subtitle=subtitle,
    )
    ax.legend(
        title="Batch size",
        frameon=False,
        loc="lower right",
    )

    fig = _figure_of(ax)
    return _close(fig) if owns_fig else fig
