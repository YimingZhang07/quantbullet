"""Draw bin-level means as curves over count or weight bars, with optional groups and facets."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain, cycle, islice, product
import math
from numbers import Real
from typing import Callable, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import numpy as np
import pandas as pd

from ..formatter import PlotFormatter, compact_number
from ..panels import label_outer_panels
from ..theme import MINIMAL_THEME, PlotTheme
from .summary import BinnedMeans


@dataclass
class BinnedMeansPlot:
    """Figure, 2-D mean and bar axes, and the exact aggregation plotted.

    Unused wrapped slots are hidden with ``None`` in ``bar_axes``. With
    ``bar_mode='none'`` all secondary axes entries are ``None``.
    """

    fig: Figure
    axes: np.ndarray
    bar_axes: np.ndarray
    data: BinnedMeans

    @property
    def summary(self) -> pd.DataFrame:
        return self.data.summary

    @property
    def bin_info(self) -> dict[str, dict]:
        return self.data.bin_info


@dataclass(frozen=True)
class SeriesStyle:
    """Appearance of one metric; ``None`` keeps the default.

    Values are Matplotlib's: ``marker="none"`` removes a default marker, and a
    color may carry alpha, e.g. ``"#11111180"``. Widths and sizes are points.
    """

    color: str | None = None
    linestyle: str | tuple | None = None
    marker: str | None = None
    line_width: float | None = None
    marker_size: float | None = None


_DEFAULT_SERIES_STYLE = SeriesStyle()


@dataclass(frozen=True)
class BinnedMeansStyle:
    """Visual settings specific to weighted-mean curves and bars.

    ``metric_styles`` maps source column names to a ``SeriesStyle``, so a metric
    keeps its look across figures whatever its position in ``y``. Names a figure
    does not draw are ignored, which lets one style serve many figures.
    """

    metric_linestyles: tuple[str, ...] = ("-", "--", "-.", ":")
    line_width: float = 1.8
    legend_line_width: float = 2.0
    marker: str | None = "o"
    marker_size: float = 3.0
    categorical_metric_markers: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X")
    categorical_marker_size: float = 5.0
    connect_categorical: bool = False
    bar_color: str = "#AEB8C2"
    bar_edgecolor: str = "none"
    total_bar_alpha: float = 0.27
    stacked_bar_alpha: float = 0.18
    bar_width_ratio: float = 0.86
    categorical_tick_rotation: float = 30.0
    metric_styles: Mapping[str, SeriesStyle] = field(default_factory=dict)

    def __post_init__(self):
        for metric, series in self.metric_styles.items():
            if not isinstance(series, SeriesStyle):
                raise TypeError(f"metric_styles[{metric!r}] must be a SeriesStyle, got {type(series).__name__}")


DEFAULT_BINNED_MEANS_STYLE = BinnedMeansStyle()
# Thinner marks for the small panels of PRINT_THEME figures.
PRINT_BINNED_MEANS_STYLE = BinnedMeansStyle(line_width=1.3, legend_line_width=1.5, marker_size=2.2)


def _override(value, default):
    """A ``SeriesStyle`` value, or the default where it is unset."""
    return default if value is None else value


def _level_label(value, first=False):
    if isinstance(value, pd.Interval):
        return f"{'[' if first or value.closed == 'both' else '('}{value.left:g}, {value.right:g}]"
    return str(value)


def _default_bin_number(value) -> str:
    return f"{value:g}"


def _closed_left(level: pd.Interval, first: bool) -> bool:
    # The first bin includes its lowest edge, as ``_level_label`` shows it.
    return first or level.closed in ("both", "left")


def _interval_label(level: pd.Interval, first: bool, number: Callable) -> str:
    opening = "[" if _closed_left(level, first) else "("
    closing = "]" if level.closed in ("both", "right") else ")"
    return f"{opening}{number(float(level.left))}, {number(float(level.right))}{closing}"


def _integer_range_label(level: pd.Interval, first: bool, number: Callable) -> str:
    """The integers a bin holds, as ``low–high``, or ``low`` when there is one."""
    left, right = float(level.left), float(level.right)
    low = math.ceil(left) if _closed_left(level, first) else math.floor(left) + 1
    high = math.floor(right) if level.closed in ("both", "right") else math.ceil(right) - 1
    if low > high:  # No integer falls in this bin; its edges still describe it.
        return _interval_label(level, first, number)
    return f"{number(low)}" if low == high else f"{number(low)}–{number(high)}"


def _x_bin_layout(levels: Sequence, display: str,
                  edge_formatter: Callable | None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Equal positions ``0..n-1``, unit widths and one label per interval x bin."""
    number = edge_formatter or _default_bin_number
    label = _interval_label if display == "interval" else _integer_range_label
    labels = [label(level, index == 0, number) for index, level in enumerate(levels)]
    return np.arange(len(levels), dtype=float), np.ones(len(levels)), labels


def draw_binned_means(
    data: BinnedMeans,
    *,
    # Layout
    bar_mode: Literal["total", "stacked", "none"] = "total",
    bar_value: Literal["count", "weight"] = "count",
    bar_parts: Sequence[tuple[str, str] | tuple[str, str, str]] | None = None,
    wrap: int | None = None,
    pad_to_wrap: bool = False,
    rows_per_figure: int | None = None,
    panel_size: tuple[float, float] = (5.2, 3.5),
    ax: plt.Axes | None = None,
    # Axes
    y_scale: Literal["shared", "free"] | tuple[float, float] = "shared",
    y_bottom: float | None = None,
    x_scale: Literal["shared", "free"] = "shared",
    x_bin_display: Literal["numeric", "interval", "integer_range"] = "numeric",
    x_bin_edge_formatter: Callable[[float], str] | None = None,
    bar_scale: Literal["shared", "free"] | float = "free",
    y_ticks: Literal["all", "outer"] = "all",
    bar_ticks: Literal["all", "outer"] = "all",
    y_titles: Literal["all", "outer"] = "all",
    bar_titles: Literal["all", "outer"] = "all",
    x_titles: Literal["all", "outer"] = "all",
    # Text
    labels: Mapping[str, str] | None = None,
    y_label: str = "Weighted mean",
    bar_label: str | None = None,
    title: str | None = None,
    y_format: str | None = None,
    legend: Literal["figure", "axes", "none"] | None = None,
    # Look
    theme: PlotTheme = MINIMAL_THEME,
    style: BinnedMeansStyle = DEFAULT_BINNED_MEANS_STYLE,
) -> BinnedMeansPlot | list[BinnedMeansPlot]:
    """Draw a ``BinnedMeans`` summary; no raw-data aggregation happens here.

    ``labels`` maps source column names to display labels; ``y_label`` and
    ``bar_label`` title the two y axes. ``y_format`` is a Python format spec,
    e.g. '.0%' for proportions. ``panel_size`` is in inches per subplot. With
    ``wrap``, the grid narrows to the number of panels when there are fewer,
    unless ``pad_to_wrap`` keeps all ``wrap`` columns (hiding empty slots),
    e.g. so pages share column widths. ``rows_per_figure`` splits that grid
    into one figure per page, each with at most that many rows and the same
    column count. ``None`` returns one ``BinnedMeansPlot``. A positive integer
    returns a list of them, including when the grid fits on one page. Every page
    keeps that many rows, so a short last page has the same chart size as a full
    page, and its empty slots are hidden. A shared
    x scale and shared or fixed y scales are taken from the whole summary, so
    a page does not refit to the panels that landed on it; ``'free'`` still
    fits each panel. Each figure gets the legend, and the outer tick labels
    and titles, that a standalone draw of that page would.
    ``rows_per_figure`` cannot be combined with ``ax``. Numeric/binned x uses
    numeric positions, categories are equally spaced. Every panel shows its x
    tick labels; ``x_scale`` chooses the range.

    Bars show row counts (``bar_value='count'``) or weight sums
    (``'weight'``, which needs a weighted summary), never duplicated across
    y metrics. ``bar_label`` defaults to 'Count' or the weight's display
    label. ``min_count`` and "No observations" still use row counts. Bar
    ticks and large numeric x ticks use K/M/B suffixes.
    ``bar_parts`` stacks named summary columns instead of the total bar or
    the group stack. Each item is ``(column, label)`` or
    ``(column, label, color)``; a missing color uses the theme palette.

    Each axis is set by its own arguments; ``y_*`` is the primary (mean)
    axis, ``bar_*`` the right-hand bar axis and ``x_*`` the x axis:

    - ``y_scale``: ``'shared'`` one range for every panel, ``'free'`` each
      panel fits its own, or ``(low, high)`` fixed, e.g. to keep figures drawn
      from subsets of one aggregation on one scale.
    - ``y_bottom``: pins the low end of the mean axis, e.g. ``0``, and keeps
      the fitted top: one top for a shared scale, on every page; each panel's
      own for a free one. A panel whose data all lie below it gets a top one
      unit higher. Not with a fixed ``y_scale``, which sets its own low end.
    - ``x_scale``: ``'shared'`` (the default) one range from the whole summary,
      reused on every page. ``'free'`` fits each panel to the x values it has
      (bins with a positive count) and does not link the panels. A short
      series fills its own axes; a long series fills its own. Missing values
      still break lines. On one panel the two choices meet. Tick labels stay
      on every panel, and ``x_titles='outer'`` still keeps the x title on the
      bottom row.
    - ``x_bin_display``: ``'numeric'`` (the default) draws interval bins at
      their midpoints with their true widths. ``'interval'`` gives every bin
      the same width and labels it by its edges, e.g. ``[0, 10]``,
      ``(10, 12]``. ``'integer_range'`` does the same with the integers a
      bin holds, e.g. ``0–10``, ``11–12``, or ``13`` for one integer; a bin
      holding none keeps its edge label. Both need interval x bins
      (``BinSpec`` edges, quantile or step), and curves stay connected.
    - ``x_bin_edge_formatter``: formats each number in those labels, e.g.
      ``lambda v: f"${v / 1e3:.0f}k"`` for ``($150k, $750k]``. It receives
      float edges, or int ends with ``'integer_range'``. Default ``f"{v:g}"``.
    - ``bar_scale``: ``'free'``, ``'shared'``, or a fixed top value.
    - ``y_ticks`` / ``bar_ticks``: ``'all'`` shows tick labels on every
      panel; ``'outer'`` keeps them on the first (y) or last (bar) panel of
      each row. ``'outer'`` needs a shared or fixed scale.
    - ``y_titles`` / ``bar_titles`` / ``x_titles``: ``'all'`` shows the axis
      title on every panel; ``'outer'`` keeps it on the first (y) or last
      (bar) panel of each row, or the lowest panel of each column (x).
      ``y_label``, ``bar_label`` and ``labels`` set the title text.

    With group, colors identify groups and line styles identify metrics (a
    single metric gets no legend entry of its own); otherwise colors
    identify metrics and lines stay solid. Categorical x
    uses unconnected markers, with marker shapes identifying metrics, unless
    ``style.connect_categorical`` is true. ``stacked`` requires group.
    Missing means break lines.

    ``style.metric_styles`` overrides those defaults by metric name. With group
    a metric's ``color`` is ignored, since color identifies the groups. On
    unconnected categorical points its ``linestyle`` is ignored.

    ``ax`` renders one panel on an existing Axes. ``legend`` defaults to a
    figure legend, or an Axes legend when ``ax`` is given; ``"none"`` lets a
    caller sharing one figure across several calls draw a single legend.
    """
    if bar_parts is not None:
        if isinstance(bar_parts, str) or not isinstance(bar_parts, Sequence) or len(bar_parts) == 0:
            raise ValueError("bar_parts must list one or more (column, label) pairs")
        for item in bar_parts:
            if (not isinstance(item, tuple) or len(item) not in (2, 3)
                    or any(not isinstance(part, str) or not part for part in item)):
                raise ValueError("each bar part must be a (column, label) or (column, label, color) tuple")
        seen: set[str] = set()
        for item in bar_parts:
            if item[0] in seen:
                raise ValueError(f"bar part column {item[0]!r} is repeated")
            seen.add(item[0])
        missing = [item[0] for item in bar_parts if item[0] not in data.summary.columns]
        if missing:
            raise ValueError(f"bar part columns are not on the summary: {missing}")
        if bar_mode == "none":
            raise ValueError("bar_parts cannot be used with bar_mode='none'")
    if bar_mode not in {"total", "stacked", "none"}:
        raise ValueError("bar_mode must be total, stacked, or none")
    if legend not in {None, "figure", "axes", "none"}:
        raise ValueError("legend must be figure, axes, or none")
    if bar_value not in {"count", "weight"}:
        raise ValueError("bar_value must be 'count' or 'weight'")
    if bar_value == "weight" and data.weight is None:
        raise ValueError("bar_value='weight' needs a weighted summary; pass weight= when summarizing")
    if bar_mode == "stacked" and "group" not in data.dimensions:
        raise ValueError("stacked counts require group")
    if wrap is not None and (isinstance(wrap, bool) or not isinstance(wrap, int) or wrap < 1 or "col" not in data.dimensions or "row" in data.dimensions):
        raise ValueError("wrap must be a positive integer and requires col without row")
    if rows_per_figure is not None and (isinstance(rows_per_figure, bool) or not isinstance(rows_per_figure, int)
                                        or rows_per_figure < 1):
        raise ValueError("rows_per_figure must be a positive integer")
    if rows_per_figure is not None and ax is not None:
        raise ValueError("rows_per_figure cannot be used with an existing Axes")
    if len(panel_size) != 2 or not all(np.isfinite(v) and v > 0 for v in panel_size):
        raise ValueError("panel_size must contain two positive finite values")
    y_scale_mode = y_scale if isinstance(y_scale, str) else "fixed"
    bar_scale_mode = bar_scale if isinstance(bar_scale, str) else "fixed"
    if y_scale_mode not in {"shared", "free"} and not (
            y_scale_mode == "fixed" and np.shape(y_scale) == (2,) and np.isfinite(y_scale).all() and y_scale[0] < y_scale[1]):
        raise ValueError("y_scale must be 'shared', 'free', or (low, high) with finite low < high")
    if y_bottom is not None:
        if isinstance(y_bottom, (bool, np.bool_)) or not isinstance(y_bottom, Real) or not np.isfinite(y_bottom):
            raise ValueError("y_bottom must be a finite number")
        if y_scale_mode == "fixed":
            raise ValueError("y_bottom cannot be combined with a fixed y_scale; set the low end there")
        y_bottom = float(y_bottom)
    if x_scale not in {"shared", "free"}:
        raise ValueError("x_scale must be 'shared' or 'free'")
    if x_bin_display not in {"numeric", "interval", "integer_range"}:
        raise ValueError("x_bin_display must be 'numeric', 'interval' or 'integer_range'")
    if x_bin_edge_formatter is not None:
        if not callable(x_bin_edge_formatter):
            raise TypeError("x_bin_edge_formatter must be callable")
        if x_bin_display == "numeric":
            raise ValueError("x_bin_edge_formatter needs x_bin_display 'interval' or 'integer_range'")
    if x_bin_display != "numeric" and not all(isinstance(level, pd.Interval) for level in data.levels["x"]):
        raise ValueError(f"x_bin_display={x_bin_display!r} needs interval x bins "
                         "(BinSpec edges, quantile or step)")
    if bar_scale_mode not in {"shared", "free"} and not (
            bar_scale_mode == "fixed" and not isinstance(bar_scale, bool) and np.ndim(bar_scale) == 0
            and np.isfinite(bar_scale) and bar_scale > 0):
        raise ValueError("bar_scale must be 'shared', 'free', or a positive finite top value")
    for name, value in (("y_ticks", y_ticks), ("bar_ticks", bar_ticks), ("y_titles", y_titles),
                        ("bar_titles", bar_titles), ("x_titles", x_titles)):
        if value not in {"all", "outer"}:
            raise ValueError(f"{name} must be 'all' or 'outer'")
    if y_ticks == "outer" and y_scale_mode == "free":
        raise ValueError("y_ticks='outer' needs y_scale 'shared' or fixed; free panels keep their own tick labels")
    if bar_ticks == "outer" and bar_scale_mode == "free":
        raise ValueError("bar_ticks='outer' needs bar_scale 'shared' or fixed; free panels keep their own tick labels")
    if not theme.palette:
        raise ValueError("theme.palette must contain at least one color")
    if not style.metric_linestyles:
        raise ValueError("style.metric_linestyles must contain at least one line style")
    labels = dict(labels or {})
    bar_column = "weight_sum" if bar_value == "weight" else "count"
    if bar_label is None:
        bar_label = "Count" if bar_value == "count" else labels.get(data.weight, data.weight)
    dim = data.dimensions
    categorical_x = bool(data.bin_info[dim["x"]].get("categorical", False))
    points_only = categorical_x and not style.connect_categorical
    if points_only and not style.categorical_metric_markers:
        raise ValueError("style.categorical_metric_markers must contain at least one marker")
    rows = data.levels.get("row", (None,)) or (None,)
    cols = data.levels.get("col", (None,)) or (None,)
    panels = list(product(rows, cols))
    ncols = (wrap if pad_to_wrap else min(wrap, len(cols))) if wrap else len(cols)
    if ax is not None and (len(panels) != 1 or wrap is not None):
        raise ValueError("An existing Axes accepts only a single panel")
    if x_bin_display == "numeric":
        x_positions, x_widths, x_tick_labels = data.x_positions, data.x_widths, None
    else:
        x_positions, x_widths, x_tick_labels = _x_bin_layout(data.levels["x"], x_bin_display, x_bin_edge_formatter)

    def draw_figure(figure_panels, figure_y_scale, figure_bar_scale, grid_rows=None) -> BinnedMeansPlot:
        return _draw_binned_means_figure(
            data, figure_panels, ncols, ax=ax, bar_mode=bar_mode, bar_value=bar_value, bar_column=bar_column,
            bar_label=bar_label, bar_parts=bar_parts,
            y_scale=figure_y_scale, y_bottom=y_bottom, x_scale=x_scale, bar_scale=figure_bar_scale,
            y_ticks=y_ticks, bar_ticks=bar_ticks,
            y_titles=y_titles, bar_titles=bar_titles, x_titles=x_titles, labels=labels, y_label=y_label,
            title=title, y_format=y_format, legend=legend, theme=theme, style=style, dim=dim,
            categorical_x=categorical_x, points_only=points_only, panel_size=panel_size, grid_rows=grid_rows,
            x_positions=x_positions, x_widths=x_widths * style.bar_width_ratio, x_tick_labels=x_tick_labels,
        )

    if rows_per_figure is None:
        return draw_figure(panels, y_scale, bar_scale)

    page_y_scale, page_bar_scale = y_scale, bar_scale
    # Compare the modes, not the arguments: a fixed scale may be a NumPy array.
    if y_scale_mode == "shared" or bar_scale_mode == "shared":
        # One figure decides a shared range. Later pages reuse it instead of refitting.
        probe = draw_figure(panels, y_scale, bar_scale)
        if y_scale_mode == "shared":
            page_y_scale = probe.axes.flat[0].get_ylim()
        if bar_scale_mode == "shared":
            tops = [twin.get_ylim()[1] for twin in probe.bar_axes.flat if twin is not None]
            if tops:
                page_bar_scale = max(tops)
        plt.close(probe.fig)
    page_size = rows_per_figure * ncols
    pages = []
    for start in range(0, len(panels), page_size):
        page_panels = panels[start:start + page_size]
        page = draw_figure(page_panels, page_y_scale, page_bar_scale, grid_rows=rows_per_figure)
        if len(page_panels) < page_size:
            # Constrained layout gives an empty row or column no space. Lay out a
            # full page instead, filled with other panels, and copy its positions.
            filler = islice(chain(page_panels, cycle(panels)), page_size)
            template = draw_figure(list(filler), page_y_scale, page_bar_scale, grid_rows=rows_per_figure)
            _copy_layout(template, page)
            plt.close(template.fig)
        pages.append(page)
    return pages


def _copy_layout(template: BinnedMeansPlot, page: BinnedMeansPlot) -> None:
    """Fix ``page``'s subplots where constrained layout puts ``template``'s.

    Both figures share a grid and size. ``page`` is laid out once for its
    title and legend, its subplots are then moved, and its layout engine is
    turned off so saving does not move them back.
    """
    for fig in (template.fig, page.fig):
        fig.get_layout_engine().execute(fig)
    for grid in ("axes", "bar_axes"):
        for source, target in zip(getattr(template, grid).flat, getattr(page, grid).flat):
            if source is not None and target is not None:
                target.set_position(source.get_position())
    page.fig.set_layout_engine("none")


def _draw_binned_means_figure(
    data: BinnedMeans,
    figure_panels: list[tuple],
    ncols: int,
    *,
    ax: plt.Axes | None,
    bar_mode: str,
    bar_value: str,
    bar_column: str,
    bar_label: str,
    y_scale,
    x_scale: str,
    bar_scale,
    y_ticks: str,
    bar_ticks: str,
    y_titles: str,
    bar_titles: str,
    x_titles: str,
    labels: dict,
    y_label: str,
    title: str | None,
    y_format: str | None,
    legend: str | None,
    theme: PlotTheme,
    style: BinnedMeansStyle,
    dim: dict,
    categorical_x: bool,
    points_only: bool,
    panel_size: tuple[float, float],
    x_positions: np.ndarray,
    x_widths: np.ndarray,
    x_tick_labels: list[str] | None = None,
    y_bottom: float | None = None,
    bar_parts: Sequence[tuple[str, str] | tuple[str, str, str]] | None = None,
    grid_rows: int | None = None,
) -> BinnedMeansPlot:
    """Draw ``figure_panels`` into one figure of ``ncols`` columns.

    ``x_positions`` and ``x_widths`` (already scaled for the bars) place the
    x bins; ``x_tick_labels``, when given, labels every bin. ``y_bottom``
    pins the low end of a shared or free mean axis; a fixed one ignores it.
    """
    y_scale_mode = y_scale if isinstance(y_scale, str) else "fixed"
    bar_scale_mode = bar_scale if isinstance(bar_scale, str) else "fixed"
    content_rows = int(np.ceil(len(figure_panels) / ncols)) if figure_panels else 1
    nrows = content_rows if grid_rows is None else grid_rows
    if nrows < content_rows:
        raise ValueError(f"grid_rows={nrows} is shorter than the {content_rows} content rows")
    external_ax = ax is not None
    if external_ax:
        fig, axes = ax.figure, np.array([[ax]], dtype=object)
    else:
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=x_scale == "shared",
                                 sharey=y_scale_mode != "free",
                                 figsize=(panel_size[0] * ncols, panel_size[1] * nrows), layout="constrained")
    bar_axes = np.full(axes.shape, None, dtype=object)
    palette = theme.palette
    styles = style.metric_linestyles
    groups = data.levels.get("group", (None,))
    xlevels = list(data.levels["x"])
    xpos, widths = x_positions, x_widths
    if x_tick_labels is None and categorical_x:
        x_tick_labels = [str(v) for v in xlevels]

    def series_style(index: int) -> SeriesStyle:
        return style.metric_styles.get(data.metrics[index], _DEFAULT_SERIES_STYLE)

    def metric_appearance(index: int, line_width: float) -> dict:
        series = series_style(index)
        if points_only:
            linestyle = "None"
            marker = style.categorical_metric_markers[index % len(style.categorical_metric_markers)]
            marker_size = style.categorical_marker_size
        else:
            linestyle = _override(series.linestyle, styles[index % len(styles)] if "group" in dim else "-")
            marker, marker_size = style.marker, style.marker_size
        return {"linestyle": linestyle, "marker": _override(series.marker, marker),
                "markersize": _override(series.marker_size, marker_size),
                "linewidth": _override(series.line_width, line_width)}

    def metric_color(index: int) -> str:
        return _override(series_style(index).color, palette[index % len(palette)])

    for index, (rv, cv) in enumerate(figure_panels):
        panel_ax = axes.flat[index]
        panel = data.summary
        for role, value in (("row", rv), ("col", cv)):
            if role in dim:
                panel = panel.loc[panel[role] == value]
        PlotFormatter.apply_theme(panel_ax, theme)
        panel_ax.set_axisbelow(theme.grid_below)
        twin = None
        if bar_mode != "none":
            twin = panel_ax.twinx()
            bar_axes.flat[index] = twin
            # Draw the primary axes last, with its background transparent.
            panel_ax.set_zorder(twin.get_zorder() + 1)
            panel_ax.patch.set_visible(False)
            twin.set_facecolor(panel_ax.get_facecolor())
            twin.grid(False)
            twin.set_ylabel(bar_label, fontsize=theme.label_fontsize, color=theme.muted_text_color)
            twin.tick_params(axis="y", labelsize=theme.tick_labelsize, colors=theme.muted_text_color)
            integer_bars = bar_parts is None and bar_value == "count"
            twin.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=integer_bars))
            twin.yaxis.set_major_formatter(FuncFormatter(compact_number))
            for spine in twin.spines.values():
                spine.set_visible(False)
            twin.spines["right"].set_visible(True)
            twin.spines["right"].set_color(theme.secondary_spine_color)
            if bar_parts is not None:
                bottom = np.zeros(len(xlevels))
                for part_index, item in enumerate(bar_parts):
                    column, _label, color = (*item, None)[:3]
                    heights = (
                        panel.groupby("x", observed=True)[column]
                        .sum()
                        .reindex(xlevels, fill_value=0)
                        .to_numpy(dtype=float)
                    )
                    if not np.isfinite(heights).all() or (heights < 0).any():
                        raise ValueError(f"bar part {column!r} must be finite and nonnegative")
                    twin.bar(
                        xpos, heights, bottom=bottom, width=widths,
                        color=color or palette[part_index % len(palette)],
                        alpha=style.stacked_bar_alpha if color is None else 1.0,
                        edgecolor=style.bar_edgecolor,
                    )
                    bottom += heights
            elif bar_mode == "total":
                heights = panel.groupby("x", observed=True)[bar_column].sum().reindex(xlevels, fill_value=0)
                twin.bar(xpos, heights, width=widths, color=style.bar_color,
                         alpha=style.total_bar_alpha, edgecolor=style.bar_edgecolor)
            else:
                bottom = np.zeros(len(xlevels))
                for gi, value in enumerate(groups):
                    heights = (panel.loc[panel["group"] == value].set_index("x")[bar_column]
                               .reindex(xlevels, fill_value=0).to_numpy())
                    twin.bar(xpos, heights, bottom=bottom, width=widths,
                             color=palette[gi % len(palette)], alpha=style.stacked_bar_alpha,
                             edgecolor=style.bar_edgecolor)
                    bottom += heights
            twin.set_ylim(bottom=0)
            if panel.empty or not panel[bar_column].sum():
                twin.set_ylim(0, 1)

        for gi, value in enumerate(groups):
            subset = panel.loc[panel["group"] == value] if "group" in dim else panel
            subset = subset.set_index("x").reindex(xlevels)
            for mi, metric in enumerate(data.metrics):
                color = palette[gi % len(palette)] if "group" in dim else metric_color(mi)
                panel_ax.plot(xpos, subset[f"{metric}__mean"].to_numpy(dtype=float), color=color,
                              **metric_appearance(mi, style.line_width))
        if panel.empty or not panel["count"].sum():
            panel_ax.text(0.5, 0.5, "No observations", transform=panel_ax.transAxes, ha="center",
                          color=theme.muted_text_color)

        caption = []
        for role, value in (("row", rv), ("col", cv)):
            if role in dim:
                # bin_info keeps every level, so a selected subset labels its first level correctly.
                all_levels = data.bin_info[dim[role]].get("levels", data.levels[role])
                caption.append(f"{labels.get(dim[role], dim[role])}: {_level_label(value, bool(all_levels) and value == all_levels[0])}")
        panel_ax.set_title(" | ".join(caption), fontsize=theme.title_fontsize, fontweight=theme.title_fontweight,
                           pad=theme.title_pad, loc=theme.title_loc, color=theme.title_color)
        panel_ax.set_xlabel(labels.get(dim["x"], dim["x"]), fontsize=theme.label_fontsize,
                            fontweight=theme.label_fontweight, color=theme.label_color)
        panel_ax.set_ylabel(y_label, fontsize=theme.label_fontsize, fontweight=theme.label_fontweight,
                            color=theme.label_color)
        if y_format is not None:
            panel_ax.yaxis.set_major_formatter(lambda value, _: format(value, y_format))
        if xlevels and x_tick_labels is not None:
            panel_ax.set_xticks(xpos, x_tick_labels, rotation=style.categorical_tick_rotation, ha="right")
        if data.bin_info[dim["x"]].get("datetime", False):
            locator = AutoDateLocator()
            panel_ax.xaxis.set_major_locator(locator)
            panel_ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        # Shared axes hide inner tick labels by default; undo that so the scale
        # arguments only set ranges and ``y_ticks`` alone decides what is shown.
        # This also keeps x ticks readable above a hidden last-row slot.
        panel_ax.tick_params(axis="x", labelbottom=True)
        panel_ax.tick_params(axis="y", labelleft=True)
        if len(xpos):
            fit_pos, fit_widths = xpos, widths
            if x_scale == "free":
                # Empty bins stay in the summary so a shared scale lines panels up.
                # A free panel fits the x values that panel actually has.
                occupied = panel.loc[panel["count"] > 0, "x"]
                codes = occupied.cat.codes.to_numpy()
                codes = codes[codes >= 0]
                if codes.size:
                    mask = np.zeros(len(xpos), dtype=bool)
                    mask[codes] = True
                    fit_pos, fit_widths = xpos[mask], widths[mask]
            panel_ax.set_xlim(np.min(fit_pos - fit_widths / 2) - fit_widths.min() * 0.12,
                              np.max(fit_pos + fit_widths / 2) + fit_widths.min() * 0.12)
            if x_tick_labels is None and not data.bin_info[dim["x"]].get("datetime", False) \
                    and max(abs(v) for v in panel_ax.get_xlim()) >= 1e4:
                panel_ax.xaxis.set_major_formatter(FuncFormatter(compact_number))

    # These loops must not rebind ``ax``: an external Axes receives the title below.
    for unused in list(axes.flat)[len(figure_panels):]:
        unused.set_visible(False)
    twins = [twin for twin in bar_axes.flat if twin is not None]
    if bar_scale_mode == "fixed":
        for twin in twins:
            twin.set_ylim(0, bar_scale)
    elif bar_scale_mode == "shared":
        maximum = max((twin.get_ylim()[1] for twin in twins), default=1)
        for twin in twins:
            twin.set_ylim(0, maximum)
    if y_scale_mode == "fixed":
        for primary in list(axes.flat)[:len(figure_panels)]:
            primary.set_ylim(*y_scale)
    elif y_bottom is not None:
        # After every panel is drawn, so a shared top fits all of them.
        for primary in list(axes.flat)[:len(figure_panels)]:
            top = primary.get_ylim()[1]
            primary.set_ylim(y_bottom, top if top > y_bottom else y_bottom + 1)
    label_outer_panels(axes, bar_axes, y_titles=y_titles == "outer", bar_titles=bar_titles == "outer",
                       x_titles=x_titles == "outer", y_ticks=y_ticks == "outer",
                       bar_ticks=bar_ticks == "outer")

    handles = []
    if "group" in dim:
        for gi, value in enumerate(groups):
            appearance = (metric_appearance(0, style.legend_line_width) if points_only
                          else {"linewidth": style.legend_line_width})
            handles.append(Line2D([], [], color=palette[gi % len(palette)],
                                  label=f"{labels.get(dim['group'], dim['group'])}: {_level_label(value, gi == 0)}",
                                  **appearance))
        # A single metric has no line style to tell apart; the y title names it.
        for mi, metric in enumerate(data.metrics if len(data.metrics) > 1 else ()):
            appearance = metric_appearance(mi, style.legend_line_width)
            if not points_only:
                # The common marker can obscure a short dashed legend sample.
                appearance["marker"] = series_style(mi).marker
            handles.append(Line2D([], [], color=theme.label_color,
                                  label=labels.get(metric, metric), **appearance))
    else:
        handles = [Line2D([], [], color=metric_color(mi), label=labels.get(metric, metric),
                          **metric_appearance(mi, style.legend_line_width))
                   for mi, metric in enumerate(data.metrics)]
    if bar_parts is not None:
        for part_index, item in enumerate(bar_parts):
            _column, label, color = (*item, None)[:3]
            handles.append(Patch(
                facecolor=color or palette[part_index % len(palette)],
                alpha=style.stacked_bar_alpha if color is None else 1.0,
                edgecolor=style.bar_edgecolor,
                label=label,
            ))
    elif bar_mode == "total":
        handles.append(Patch(facecolor=style.bar_color, alpha=style.total_bar_alpha,
                             edgecolor=style.bar_edgecolor, label=f"{bar_label} (right axis)"))
    elif bar_mode == "stacked":
        for gi, value in enumerate(groups):
            handles.append(Patch(facecolor=palette[gi % len(palette)],
                                 alpha=style.stacked_bar_alpha, edgecolor=style.bar_edgecolor,
                                 label=f"{bar_label}: {_level_label(value, gi == 0)} (right axis)"))
    placement = legend or ("axes" if external_ax else "figure")
    if placement == "axes":
        axes.flat[0].legend(handles=handles, frameon=theme.legend_frameon, fontsize=theme.legend_fontsize)
    elif placement == "figure":
        fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4),
                   frameon=theme.legend_frameon, fontsize=theme.legend_fontsize)
    if title and not external_ax:
        title_size = theme.figure_title_fontsize
        fig.suptitle(title, fontsize=theme.title_fontsize + 2 if title_size is None else title_size,
                     fontweight=theme.title_fontweight, color=theme.title_color)
    elif title:
        ax.set_title(title)
    return BinnedMeansPlot(fig, axes, bar_axes, data)


