"""Draw bin-level means as curves over count or weight bars, with optional groups and facets."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Literal, Mapping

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


# Gap beyond the outer half-bar, as a fraction of the narrowest drawn bar.
_X_EDGE_PAD = 0.12


def padded_x_limits(positions: np.ndarray, widths: np.ndarray, *,
                    bar_width_ratio: float = DEFAULT_BINNED_MEANS_STYLE.bar_width_ratio) -> tuple[float, float]:
    """Axis limits that frame bars centered at ``positions``.

    ``widths`` are bin widths before ``bar_width_ratio`` (the fraction of each
    bin the bar occupies). The window reaches half a drawn bar past the
    outermost bars, then another 12% of the narrowest drawn bar.
    ``draw_binned_means`` uses this for ``x_scale='shared'`` and ``'free'``.
    A fixed ``x_scale=(low, high)`` is the exact axis range, so pass this
    result to put other panels on one summary's fitted window.
    """
    positions = np.asarray(positions, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if positions.shape != widths.shape or positions.ndim != 1 or positions.size == 0:
        raise ValueError("positions and widths must be non-empty 1-D arrays of the same length")
    if not np.isfinite(positions).all() or not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("positions must be finite and widths must be positive")
    if isinstance(bar_width_ratio, bool) or not np.isfinite(bar_width_ratio) or bar_width_ratio <= 0:
        raise ValueError("bar_width_ratio must be a positive finite value")
    drawn = widths * bar_width_ratio
    margin = float(np.min(drawn)) * _X_EDGE_PAD
    return (float(np.min(positions - drawn / 2) - margin), float(np.max(positions + drawn / 2) + margin))


def draw_binned_means(
    data: BinnedMeans,
    *,
    # Layout
    bar_mode: Literal["total", "stacked", "none"] = "total",
    bar_value: Literal["count", "weight"] = "count",
    wrap: int | None = None,
    pad_to_wrap: bool = False,
    panel_size: tuple[float, float] = (5.2, 3.5),
    ax: plt.Axes | None = None,
    # Axes
    y_scale: Literal["shared", "free"] | tuple[float, float] = "shared",
    x_scale: Literal["shared", "free"] | tuple[float, float] = "shared",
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
) -> BinnedMeansPlot:
    """Draw a ``BinnedMeans`` summary; no raw-data aggregation happens here.

    ``labels`` maps source column names to display labels; ``y_label`` and
    ``bar_label`` title the two y axes. ``y_format`` is a Python format spec,
    e.g. '.0%' for proportions. ``panel_size`` is in inches per subplot. With
    ``wrap``, the grid narrows to the number of panels when there are fewer,
    unless ``pad_to_wrap`` keeps all ``wrap`` columns (hiding empty slots),
    e.g. so pages share column widths. Numeric/binned x uses numeric positions,
    categories are equally spaced. Every panel shows its x tick labels;
    ``x_scale`` chooses the range.

    Bars show row counts (``bar_value='count'``) or weight sums
    (``'weight'``, which needs a weighted summary), never duplicated across
    y metrics. ``bar_label`` defaults to 'Count' or the weight's display
    label. ``min_count`` and "No observations" still use row counts. Bar
    ticks and large numeric x ticks use K/M/B suffixes.

    Each axis is set by its own arguments; ``y_*`` is the primary (mean)
    axis, ``bar_*`` the right-hand bar axis and ``x_*`` the x axis:

    - ``y_scale``: ``'shared'`` one range for every panel, ``'free'`` each
      panel fits its own, or ``(low, high)`` fixed, e.g. to keep figures drawn
      from subsets of one aggregation on one scale.
    - ``x_scale``: the same three choices. ``'shared'`` fits every x level of
      the summary on one linked range. ``'free'`` fits the bins with a positive
      count on that panel, and each panel keeps its own range; a panel with no
      such bins keeps every x level. ``(low, high)`` is the exact axis range,
      in plotted units (matplotlib date numbers for dates). ``'shared'`` and
      ``'free'`` build their range with ``padded_x_limits``; pass that result
      as the fixed range to reuse one summary's window on panels drawn separately.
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

    ``ax`` renders one panel on an existing Axes. ``x_scale=(low, high)`` sets
    that panel's range; ``'shared'`` fits every x level and ``'free'`` fits the
    bins with a positive count. ``legend`` defaults to a figure legend, or an
    Axes legend when ``ax`` is given; ``"none"`` lets a caller sharing one
    figure across several calls draw a single legend.
    """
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
    if len(panel_size) != 2 or not all(np.isfinite(v) and v > 0 for v in panel_size):
        raise ValueError("panel_size must contain two positive finite values")
    y_scale_mode = y_scale if isinstance(y_scale, str) else "fixed"
    x_scale_mode = x_scale if isinstance(x_scale, str) else "fixed"
    bar_scale_mode = bar_scale if isinstance(bar_scale, str) else "fixed"
    if y_scale_mode not in {"shared", "free"} and not (
            y_scale_mode == "fixed" and np.shape(y_scale) == (2,) and np.isfinite(y_scale).all() and y_scale[0] < y_scale[1]):
        raise ValueError("y_scale must be 'shared', 'free', or (low, high) with finite low < high")
    if x_scale_mode not in {"shared", "free"} and not (
            x_scale_mode == "fixed" and np.shape(x_scale) == (2,) and np.isfinite(x_scale).all() and x_scale[0] < x_scale[1]):
        raise ValueError("x_scale must be 'shared', 'free', or (low, high) with finite low < high")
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
    nrows = int(np.ceil(len(panels) / ncols)) if wrap else len(rows)
    external_ax = ax is not None
    if external_ax:
        if len(panels) != 1 or wrap is not None:
            raise ValueError("An existing Axes accepts only a single panel")
        fig, axes = ax.figure, np.array([[ax]], dtype=object)
    else:
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=x_scale_mode != "free",
                                 sharey=y_scale_mode != "free",
                                 figsize=(panel_size[0] * ncols, panel_size[1] * nrows), layout="constrained")
    bar_axes = np.full(axes.shape, None, dtype=object)
    palette = theme.palette
    styles = style.metric_linestyles
    groups = data.levels.get("group", (None,))
    xlevels = list(data.levels["x"])
    xpos, widths = data.x_positions, data.x_widths * style.bar_width_ratio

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

    for index, (rv, cv) in enumerate(panels):
        ax = axes.flat[index]
        panel = data.summary
        for role, value in (("row", rv), ("col", cv)):
            if role in dim:
                panel = panel.loc[panel[role] == value]
        PlotFormatter.apply_theme(ax, theme)
        ax.set_axisbelow(theme.grid_below)
        twin = None
        if bar_mode != "none":
            twin = ax.twinx()
            bar_axes.flat[index] = twin
            # Draw the primary axes last, with its background transparent.
            ax.set_zorder(twin.get_zorder() + 1)
            ax.patch.set_visible(False)
            twin.set_facecolor(ax.get_facecolor())
            twin.grid(False)
            twin.set_ylabel(bar_label, fontsize=theme.label_fontsize, color=theme.muted_text_color)
            twin.tick_params(axis="y", labelsize=theme.tick_labelsize, colors=theme.muted_text_color)
            twin.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=bar_value == "count"))
            twin.yaxis.set_major_formatter(FuncFormatter(compact_number))
            for spine in twin.spines.values():
                spine.set_visible(False)
            twin.spines["right"].set_visible(True)
            twin.spines["right"].set_color(theme.secondary_spine_color)
            if bar_mode == "total":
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
                ax.plot(xpos, subset[f"{metric}__mean"].to_numpy(dtype=float), color=color,
                        **metric_appearance(mi, style.line_width))
        if panel.empty or not panel["count"].sum():
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center",
                    color=theme.muted_text_color)

        caption = []
        for role, value in (("row", rv), ("col", cv)):
            if role in dim:
                # bin_info keeps every level, so a selected subset labels its first level correctly.
                all_levels = data.bin_info[dim[role]].get("levels", data.levels[role])
                caption.append(f"{labels.get(dim[role], dim[role])}: {_level_label(value, bool(all_levels) and value == all_levels[0])}")
        ax.set_title(" | ".join(caption), fontsize=theme.title_fontsize, fontweight=theme.title_fontweight,
                     pad=theme.title_pad, loc=theme.title_loc, color=theme.title_color)
        ax.set_xlabel(labels.get(dim["x"], dim["x"]), fontsize=theme.label_fontsize,
                      fontweight=theme.label_fontweight, color=theme.label_color)
        ax.set_ylabel(y_label, fontsize=theme.label_fontsize, fontweight=theme.label_fontweight, color=theme.label_color)
        if y_format is not None:
            ax.yaxis.set_major_formatter(lambda value, _: format(value, y_format))
        if xlevels and categorical_x:
            ax.set_xticks(xpos, [str(v) for v in xlevels],
                          rotation=style.categorical_tick_rotation, ha="right")
        if data.bin_info[dim["x"]].get("datetime", False):
            locator = AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        # Shared axes hide inner tick labels by default; undo that so the scale
        # arguments only set ranges and ``y_ticks`` alone decides what is shown.
        # This also keeps x ticks readable above a hidden last-row slot.
        ax.tick_params(axis="x", labelbottom=True)
        ax.tick_params(axis="y", labelleft=True)
        if x_scale_mode == "fixed":
            limits = (float(x_scale[0]), float(x_scale[1]))
        elif len(xpos):
            fit_pos, fit_widths = data.x_positions, data.x_widths
            if x_scale_mode == "free":
                # Empty bins stay in the summary so shared panels line up; a free panel fits what it has.
                occupied = panel.loc[panel["count"] > 0, "x"]
                codes = occupied.cat.codes.to_numpy()
                codes = codes[codes >= 0]
                if codes.size:
                    mask = np.zeros(len(xpos), dtype=bool)
                    mask[codes] = True
                    fit_pos, fit_widths = fit_pos[mask], fit_widths[mask]
            limits = padded_x_limits(fit_pos, fit_widths, bar_width_ratio=style.bar_width_ratio)
        else:
            limits = None
        if limits is not None:
            ax.set_xlim(*limits)
            if not categorical_x and not data.bin_info[dim["x"]].get("datetime", False) \
                    and max(abs(v) for v in limits) >= 1e4:
                ax.xaxis.set_major_formatter(FuncFormatter(compact_number))

    # These loops must not rebind ``ax``: an external Axes receives the title below.
    for unused in list(axes.flat)[len(panels):]:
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
        for primary in list(axes.flat)[:len(panels)]:
            primary.set_ylim(*y_scale)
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
    if bar_mode == "total":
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


