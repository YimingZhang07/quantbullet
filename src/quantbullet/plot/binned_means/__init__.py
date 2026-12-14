"""Binned means: weighted means of y per bin of x, drawn over count or weight bars.

The three verbs share one summary object, ``BinnedMeans``:

- ``summarize_binned_means`` aggregates raw rows once (``summary``);
- ``draw_binned_means`` draws a summary, or any subset of it (``draw``);
- ``plot_binned_means`` does both in one call.

``BinSpec`` (``binning``) says how each dimension is cut into bins.
"""
from __future__ import annotations

from typing import Callable, Literal, Mapping, Sequence

from ..theme import MINIMAL_THEME, PlotTheme
from .binning import BinSpec
from .draw import (DEFAULT_BINNED_MEANS_STYLE, PRINT_BINNED_MEANS_STYLE, BinnedMeansPlot, BinnedMeansStyle,
                   SeriesStyle, draw_binned_means)
from .summary import BinnedMeans, summarize_binned_means

__all__ = [
    "BinSpec", "BinnedMeans", "BinnedMeansPlot", "BinnedMeansStyle", "SeriesStyle",
    "DEFAULT_BINNED_MEANS_STYLE", "PRINT_BINNED_MEANS_STYLE",
    "draw_binned_means", "plot_binned_means", "summarize_binned_means",
]


def plot_binned_means(
    df,
    *,
    # Data
    x: str,
    y: str | Sequence[str],
    group: str | None = None,
    row: str | None = None,
    col: str | None = None,
    # Aggregation
    weight: str | None = None,
    bins: Mapping[str, BinSpec] | None = None,
    y_transform: Callable | None = None,
    min_count: int = 0,
    # Layout
    bar_mode: Literal["total", "stacked", "none"] = "total",
    bar_value: Literal["count", "weight"] = "count",
    wrap: int | None = None,
    rows_per_figure: int | None = None,
    panel_size: tuple[float, float] = (5.2, 3.5),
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
    # Look
    theme: PlotTheme = MINIMAL_THEME,
    style: BinnedMeansStyle = DEFAULT_BINNED_MEANS_STYLE,
) -> BinnedMeansPlot | list[BinnedMeansPlot]:
    """Aggregate then draw; see ``summarize_binned_means`` and ``draw_binned_means``.

    ``y_transform`` applies to bin-level means after weighting (e.g. SMM ->
    CPR); ``min_count`` hides curve values for bins with fewer rows while
    keeping their bars. ``bar_value='weight'`` sizes bars by the summed
    ``weight`` instead of rows. ``y_scale`` / ``x_scale`` / ``bar_scale`` set each axis's range,
    ``y_ticks`` / ``bar_ticks`` the y tick labels and
    ``y_titles`` / ``bar_titles`` / ``x_titles`` the axis titles.
    ``y_bottom`` pins the low end of the mean axis and keeps the fitted top.
    ``x_bin_display='interval'`` or ``'integer_range'`` draws unequal x bins
    with equal widths and labels them by their edges or integers;
    ``x_bin_edge_formatter`` formats the numbers in those labels.
    ``rows_per_figure`` splits the grid into pages and returns a list of
    figures; ``None`` returns the single figure.
    ``style.metric_styles`` sets a metric's color and line by name.

    Example::

        result = plot_binned_means(
            df, x="incentive", y=["historical_cpr", "model_cpr"],
            weight="upb", bins={"incentive": BinSpec.step(0.25)},
            col="vintage", wrap=3, y_format=".0%",
        )
    """
    data = summarize_binned_means(df, x=x, y=y, weight=weight, group=group,
                                  row=row, col=col, bins=bins)
    if y_transform is not None:
        data = data.transform_means(y_transform)
    if min_count:
        data = data.mask_sparse(min_count)
    return draw_binned_means(data, bar_mode=bar_mode, bar_value=bar_value, wrap=wrap,
                             rows_per_figure=rows_per_figure, panel_size=panel_size,
                             y_scale=y_scale, y_bottom=y_bottom, x_scale=x_scale, x_bin_display=x_bin_display,
                             x_bin_edge_formatter=x_bin_edge_formatter, bar_scale=bar_scale, y_ticks=y_ticks,
                             bar_ticks=bar_ticks, y_titles=y_titles, bar_titles=bar_titles,
                             x_titles=x_titles, labels=labels, y_label=y_label, bar_label=bar_label, title=title,
                             y_format=y_format, theme=theme, style=style)
