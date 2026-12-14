"""Drawing: counts, legends, dates, facets, and per-axis scales, tick labels and titles."""
from dataclasses import replace
from datetime import date
from io import BytesIO
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
import polars as pl
import pytest

from quantbullet.plot.binned_means import (DEFAULT_BINNED_MEANS_STYLE, BinnedMeans, BinnedMeansPlot, BinSpec,
                                           SeriesStyle, draw_binned_means, plot_binned_means,
                                           summarize_binned_means)
from quantbullet.plot.theme import MINIMAL_THEME
from tests.plot.helpers import LEVELS, facet_frame, visible_tick_labels


def test_falsey_facets_do_not_mix_and_count_not_duplicated():
    df = pd.DataFrame({"x": [1, 2, 1, 2], "a": [10., 20., 30., 40.],
                       "b": [11., 21., 31., 41.], "g": [0, 0, 1, 1]})
    result = plot_binned_means(df, x="x", y=["a", "b"], col="g")
    np.testing.assert_array_equal(result.axes[0, 0].lines[0].get_ydata(), [10, 20])
    np.testing.assert_array_equal(result.axes[0, 1].lines[0].get_ydata(), [30, 40])
    assert sum(p.get_height() for ax in result.bar_axes.flat for p in ax.patches) == 4
    assert "g: 0" in result.axes[0, 0].get_title()


def test_group_row_and_col_combine():
    df = pd.MultiIndex.from_product([[0, 1]] * 4, names=["r", "c", "g", "x"]).to_frame(index=False)
    df["y"] = np.arange(16.)
    result = plot_binned_means(df, x="x", y="y", group="g", row="r", col="c", bar_mode="stacked")
    assert result.axes.shape == (2, 2)
    for (r, c), ax in np.ndenumerate(result.axes):
        for g, line in enumerate(ax.lines):
            expected = df.loc[(df["r"] == r) & (df["c"] == c) & (df["g"] == g), "y"]
            np.testing.assert_array_equal(line.get_ydata(), expected)
    assert sum(p.get_height() for ax in result.bar_axes.flat for p in ax.patches) == 16
    assert result.axes[1, 0].get_title() == "r: 1 | c: 0"


def test_pad_to_wrap_keeps_every_wrap_column():
    data = summarize_binned_means(facet_frame(), x="x", y="y", col="f", bins={"x": BinSpec.step(.25)}).select(
        "col", ["a", "b"])
    assert draw_binned_means(data, wrap=3).axes.shape == (1, 2)
    padded = draw_binned_means(data, wrap=3, pad_to_wrap=True)
    assert padded.axes.shape == (1, 3) and not padded.axes[0, 2].get_visible()


@pytest.mark.parametrize("backend",["pandas","polars"])
def test_plot_counts_mask_and_fixed_markers(backend):
    records={"x":[-.75,-.6,-.5,-.4,-.2],"y":[0.,1.,0.,1.,0.],
             "p":[.1,.4,.2,.3,.2],"w":[1.,3.,2.,1.,1.]}
    source=pl.DataFrame(records) if backend=="polars" else pd.DataFrame(records)
    result=plot_binned_means(source,x="x",y=["y","p"],weight="w",
                              bins={"x":BinSpec.round(.25)},min_count=2)
    np.testing.assert_allclose(result.axes[0,0].lines[0].get_xdata(),[-.75,-.5,-.25])
    np.testing.assert_allclose(result.axes[0,0].lines[0].get_ydata(),[np.nan,4/6,np.nan],equal_nan=True)
    assert [bar.get_height() for bar in result.bar_axes[0,0].patches]==[1,3,1]
    assert result.axes[0,0].lines[0].get_markersize()==result.axes[0,0].lines[1].get_markersize()
    legends=[text.get_text() for legend in result.fig.legends for text in legend.get_texts()]
    assert "Count (right axis)" in legends and "Size" not in legends


def test_date_positions_preserve_calendar_gaps():
    df=pl.DataFrame({"x":[date(2025,1,1),date(2025,3,1)],"y":[.1,.2]})
    result=plot_binned_means(df,x="x",y="y")
    positions=result.axes[0,0].lines[0].get_xdata()
    assert positions[1]-positions[0]==59  # true dates, not two categorical positions
    assert result.bar_axes[0,0].get_ylabel()=="Count"


def test_existing_axes_legend_placement_and_empty_input():
    fig,axes=plt.subplots(1,2)
    data=BinnedMeans.from_summary(pd.DataFrame({"x":[1,2],"count":[2,1],"y":[.1,.2]}),
                                      x="x",mean_columns={"y":"y"})
    plotted=draw_binned_means(data,ax=axes[0])
    assert plotted.fig is fig and plotted.axes[0,0] is axes[0]
    assert not fig.legends and axes[0].get_legend() is not None
    draw_binned_means(data,ax=axes[1],legend="none")
    assert axes[1].get_legend() is None
    with pytest.raises(ValueError,match="legend"):
        draw_binned_means(data,legend="side")
    empty=pl.DataFrame({"x":[],"y":[]},schema={"x":pl.Float64,"y":pl.Float64})
    result=plot_binned_means(empty,x="x",y="y",bins={"x":BinSpec.quantile(4)})
    assert result.summary.empty and result.axes.shape==(1,1)


def test_falsey_facets_keep_separate_counts():
    df=pl.DataFrame({"x":[1,2,1],"facet":[False,False,True],"y":[.1,.2,.8]})
    result=plot_binned_means(df,x="x",y="y",col="facet",wrap=3,bar_scale="shared")
    np.testing.assert_allclose(result.axes[0,0].lines[0].get_ydata(),[.1,.2])
    np.testing.assert_allclose(result.axes[0,1].lines[0].get_ydata(),[.8,np.nan],equal_nan=True)
    assert [sum(p.get_height() for p in ax.patches) for ax in result.bar_axes.flat]==[2,1]


def test_external_axes_title_stays_on_the_curve_axes_with_shared_counts():
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], bins={"x": BinSpec.step(.25)})
    _, ax = plt.subplots()
    result = draw_binned_means(data, ax=ax, bar_scale="shared", title="Panel")
    assert ax.get_title() == "Panel"
    assert result.bar_axes[0, 0].get_title() == ""


def test_outer_titles_and_fixed_count_scale():
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    result = draw_binned_means(data, wrap=3, pad_to_wrap=True, bar_scale=2e5, y_titles="outer",
                                bar_titles="outer", x_titles="outer", y_ticks="outer",
                                bar_ticks="outer", y_label="Rate")
    axes, twins = result.axes, result.bar_axes
    assert [ax.get_ylabel() for ax in axes[0]] == ["Rate", "", ""]
    assert [twin.get_ylabel() for twin in twins[0]] == ["", "", "Count"]
    assert not axes[1, 2].get_visible() and twins[1, 1].get_ylabel() == "Count"
    # Only panels with a visible panel below drop the x label.
    assert [ax.get_xlabel() for ax in axes[0]] == ["", "", "x"]
    assert all(twin.get_ylim() == (0, 2e5) for twin in twins.flat if twin is not None)
    assert "200K" in visible_tick_labels(result.fig, twins[0, 2].yaxis)
    assert visible_tick_labels(result.fig, twins[0, 0].yaxis) == []


@pytest.mark.parametrize("y_scale,y_ticks,ticks", [
    ("free", "all", [True, True, True]),
    ("shared", "all", [True, True, True]),  # a shared scale alone keeps every tick label
    ("shared", "outer", [True, False, False]),
    ((0, .2), "all", [True, True, True]),
    ((0, .2), "outer", [True, False, False]),
])
def test_primary_scale_and_tick_labels_are_separate(y_scale, y_ticks, ticks):
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    result = draw_binned_means(data, wrap=3, pad_to_wrap=True, y_scale=y_scale, y_ticks=y_ticks)
    row = result.axes[0]
    assert [bool(visible_tick_labels(result.fig, ax.yaxis)) for ax in row] == ticks
    assert (len({ax.get_ylim() for ax in row}) == 1) == (y_scale != "free")


@pytest.mark.parametrize("y_ticks,bar_ticks", [("outer", "all"), ("all", "outer")])
def test_each_y_axis_sets_its_own_tick_labels(y_ticks, bar_ticks):
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    result = draw_binned_means(data, wrap=3, pad_to_wrap=True, y_scale="shared", bar_scale="shared",
                                y_ticks=y_ticks, bar_ticks=bar_ticks)
    primary = [bool(visible_tick_labels(result.fig, ax.yaxis)) for ax in result.axes[0]]
    counts = [bool(visible_tick_labels(result.fig, twin.yaxis)) for twin in result.bar_axes[0]]
    assert primary == ([True, False, False] if y_ticks == "outer" else [True] * 3)
    assert counts == ([False, False, True] if bar_ticks == "outer" else [True] * 3)


def test_axis_titles_and_tick_labels_are_independent():
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    shared = dict(wrap=3, pad_to_wrap=True, y_scale="shared", bar_scale="shared", y_label="Rate")
    titles_only = draw_binned_means(data, y_titles="outer", bar_titles="outer", x_titles="outer", **shared)
    axes, twins = titles_only.axes[0], titles_only.bar_axes[0]
    assert [ax.get_ylabel() for ax in axes] == ["Rate", "", ""]
    assert [twin.get_ylabel() for twin in twins] == ["", "", "Count"]
    assert all(visible_tick_labels(titles_only.fig, ax.yaxis) for ax in [*axes, *twins])
    ticks_only = draw_binned_means(data, y_ticks="outer", bar_ticks="outer", **shared)
    axes, twins = ticks_only.axes[0], ticks_only.bar_axes[0]
    assert [ax.get_ylabel() for ax in axes] == ["Rate"] * 3
    assert [bool(visible_tick_labels(ticks_only.fig, ax.yaxis)) for ax in axes] == [True, False, False]
    assert [bool(visible_tick_labels(ticks_only.fig, twin.yaxis)) for twin in twins] == [False, False, True]


@pytest.mark.parametrize("titles", [
    dict(y_titles="outer"), dict(bar_titles="outer"), dict(x_titles="outer"),
    dict(y_titles="outer", x_titles="outer"),
])
def test_each_axis_sets_its_own_titles(titles):
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    result = draw_binned_means(data, wrap=3, pad_to_wrap=True, y_label="Rate", **titles)
    axes, twins = result.axes[0], result.bar_axes[0]
    outer = {name: value == "outer" for name, value in titles.items()}
    assert [ax.get_ylabel() for ax in axes] == (["Rate", "", ""] if outer.get("y_titles") else ["Rate"] * 3)
    assert [twin.get_ylabel() for twin in twins] == (["", "", "Count"] if outer.get("bar_titles") else ["Count"] * 3)
    # Columns with a visible panel below drop the x title only under x_titles='outer'.
    assert [ax.get_xlabel() for ax in axes] == (["", "", "x"] if outer.get("x_titles") else ["x"] * 3)


def test_outer_tick_labels_need_a_common_scale_and_valid_values():
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    with pytest.raises(ValueError, match="y_ticks='outer' needs"):
        draw_binned_means(data, wrap=3, y_scale="free", y_ticks="outer")
    with pytest.raises(ValueError, match="bar_ticks='outer' needs"):
        draw_binned_means(data, wrap=3, bar_scale="free", bar_ticks="outer")
    for bad in (dict(y_ticks=True), dict(bar_ticks="inner"), dict(x_titles="none")):
        with pytest.raises(ValueError, match="must be 'all' or 'outer'"):
            draw_binned_means(data, wrap=3, **bad)
    for bad in ("same", True, 0, -1., float("nan")):
        with pytest.raises(ValueError, match="bar_scale"):
            draw_binned_means(data, wrap=3, bar_scale=bad)


def test_fixed_primary_range_applies_to_every_panel():
    data = summarize_binned_means(facet_frame(), x="x", y=["y", "p"], col="f", bins={"x": BinSpec.step(.25)})
    result = draw_binned_means(data, wrap=3, pad_to_wrap=True, y_scale=(-.01, .2))
    assert [ax.get_ylim() for ax in result.axes.flat[:len(LEVELS)]] == [(-.01, .2)] * len(LEVELS)
    for bad in ((.2, .1), (0, float("inf")), (0,), "same", True):
        with pytest.raises(ValueError, match="y_scale"):
            draw_binned_means(data, wrap=3, y_scale=bad)


@pytest.mark.parametrize("bar_mode", ["total", "stacked"])
def test_weight_bars_sum_the_weight_and_take_its_label(bar_mode):
    df = pl.DataFrame({"x": [1, 1, 2, 2], "g": ["a", "b", "a", "b"],
                       "y": [.1, .2, .3, None], "w": [100., 50., 200., 25.]})
    result = plot_binned_means(df, x="x", y="y", weight="w", group="g", bar_mode=bar_mode,
                               bar_value="weight", labels={"w": "UPB"})
    bars = result.bar_axes[0, 0]
    heights = [bar.get_height() for bar in bars.patches]
    # The row with a missing y still adds its weight.
    assert heights == ([150., 225.] if bar_mode == "total" else [100., 200., 50., 25.])
    assert bars.get_ylabel() == "UPB"
    legend = [text.get_text() for text in result.fig.legends[0].get_texts()]
    assert ("UPB (right axis)" in legend) if bar_mode == "total" else ("UPB: a (right axis)" in legend)
    counted = plot_binned_means(df, x="x", y="y", weight="w", bar_label="Loan-months")
    assert [bar.get_height() for bar in counted.bar_axes[0, 0].patches] == [2, 2]
    assert counted.bar_axes[0, 0].get_ylabel() == "Loan-months"


def test_weight_bars_need_a_weight_and_a_known_value():
    df = pl.DataFrame({"x": [1, 2], "y": [.1, .2], "w": [1., 2.]})
    with pytest.raises(ValueError, match="needs a weighted summary"):
        plot_binned_means(df, x="x", y="y", bar_value="weight")
    with pytest.raises(ValueError, match="bar_value must be"):
        plot_binned_means(df, x="x", y="y", weight="w", bar_value="upb")
    unlabeled = plot_binned_means(df, x="x", y="y", weight="w", bar_value="weight")
    assert unlabeled.bar_axes[0, 0].get_ylabel() == "w"  # the column name without a label


def _metrics_frame():
    return pd.DataFrame({"x": [1, 2, 1, 2], "g": ["p", "p", "q", "q"],
                         "a": [.1, .2, .3, .4], "b": [.2, .3, .4, .5], "c": [.3, .4, .5, .6]})


def _with_metric_styles(**metric_styles):
    return replace(DEFAULT_BINNED_MEANS_STYLE, metric_styles=metric_styles)


def _legend_handles(result):
    legend = result.fig.legends[0]
    return dict(zip((text.get_text() for text in legend.get_texts()), legend.legend_handles))


def test_metrics_without_a_style_keep_their_position_defaults():
    palette = MINIMAL_THEME.palette
    plain = plot_binned_means(_metrics_frame(), x="x", y=["a", "b"]).axes[0, 0].lines
    assert [line.get_color() for line in plain] == list(palette[:2])
    assert [line.get_linestyle() for line in plain] == ["-", "-"]
    grouped = plot_binned_means(_metrics_frame(), x="x", y=["a", "b"], group="g").axes[0, 0].lines
    assert [line.get_color() for line in grouped] == [palette[0], palette[0], palette[1], palette[1]]
    assert [line.get_linestyle() for line in grouped] == ["-", "--", "-", "--"]


def test_metric_style_sets_lines_and_legend_by_name():
    style = _with_metric_styles(b=SeriesStyle(color="#111111", linestyle="--", line_width=3.0, marker="s",
                                              marker_size=6.0),
                                not_drawn=SeriesStyle(color="#222222"))
    result = plot_binned_means(_metrics_frame(), x="x", y=["a", "b", "c"], style=style)
    styled = result.axes[0, 0].lines[1]
    assert (styled.get_color(), styled.get_linestyle(), styled.get_linewidth()) == ("#111111", "--", 3.0)
    assert (styled.get_marker(), styled.get_markersize()) == ("s", 6.0)
    # Unstyled metrics keep the palette slot of their position.
    palette = MINIMAL_THEME.palette
    assert [line.get_color() for line in result.axes[0, 0].lines] == [palette[0], "#111111", palette[2]]
    assert result.axes[0, 0].lines[0].get_linewidth() == DEFAULT_BINNED_MEANS_STYLE.line_width

    handles = _legend_handles(result)
    assert (handles["b"].get_color(), handles["b"].get_linestyle()) == ("#111111", "--")
    assert (handles["b"].get_linewidth(), handles["b"].get_marker()) == (3.0, "s")
    assert handles["a"].get_linewidth() == DEFAULT_BINNED_MEANS_STYLE.legend_line_width


def test_metric_style_follows_the_metric_when_y_is_reordered():
    style = _with_metric_styles(a=SeriesStyle(color="#111111", linestyle=":"))
    for y, position in ((["a", "b"], 0), (["b", "a"], 1)):
        line = plot_binned_means(_metrics_frame(), x="x", y=y, style=style).axes[0, 0].lines[position]
        assert (line.get_color(), line.get_linestyle()) == ("#111111", ":")


def test_marker_none_removes_the_default_marker():
    style = _with_metric_styles(a=SeriesStyle(marker="none"))
    lines = plot_binned_means(_metrics_frame(), x="x", y=["a", "b"], style=style).axes[0, 0].lines
    assert lines[0].get_marker() == "none"
    assert lines[1].get_marker() == DEFAULT_BINNED_MEANS_STYLE.marker


def test_with_group_color_stays_with_the_groups_and_the_rest_applies():
    palette = MINIMAL_THEME.palette
    style = _with_metric_styles(a=SeriesStyle(color="#111111", linestyle=":", marker="s"))
    result = plot_binned_means(_metrics_frame(), x="x", y=["a", "b"], group="g", bar_mode="stacked", style=style)
    lines = result.axes[0, 0].lines
    assert [line.get_color() for line in lines] == [palette[0], palette[0], palette[1], palette[1]]
    assert [line.get_linestyle() for line in lines] == [":", "--", ":", "--"]
    assert lines[0].get_marker() == "s"
    bars = result.bar_axes[0, 0].patches
    assert to_rgb(bars[0].get_facecolor()[:3]) == to_rgb(palette[0])
    assert to_rgb(bars[-1].get_facecolor()[:3]) == to_rgb(palette[1])

    handles = _legend_handles(result)
    assert handles["g: p"].get_color() == palette[0]
    assert (handles["a"].get_color(), handles["a"].get_linestyle()) == (MINIMAL_THEME.label_color, ":")
    # A chosen marker reaches the legend; the common default one still does not.
    assert handles["a"].get_marker() == "s"
    assert handles["b"].get_marker() in ("None", "none", "", None)


def test_metric_style_on_unconnected_categorical_points():
    frame = _metrics_frame().assign(x=["u", "v", "u", "v"])
    style = _with_metric_styles(a=SeriesStyle(color="#111111", linestyle="--", marker="D", marker_size=9.0))
    line = plot_binned_means(frame, x="x", y=["a", "b"], bins={}, style=style).axes[0, 0].lines[0]
    assert line.get_linestyle() == "None"
    assert (line.get_color(), line.get_marker(), line.get_markersize()) == ("#111111", "D", 9.0)


def _paged_frame():
    """Four columns whose means and counts differ, so a per-page refit would show."""
    rows = []
    for col, mean, count in (("a", 0.1, 1), ("b", 0.4, 3), ("c", 4.0, 2), ("d", 9.0, 8)):
        rows.extend({"x": x, "col": col, "y": mean} for x in (0, 1) for _ in range(count))
    return pd.DataFrame(rows)


def test_rows_per_figure_defaults_to_one_figure():
    data = summarize_binned_means(_paged_frame(), x="x", y="y", col="col")
    single = draw_binned_means(data, wrap=2)
    assert isinstance(single, BinnedMeansPlot)
    assert single.axes.shape == (2, 2)


def test_rows_per_figure_splits_a_grid_and_keeps_shared_limits():
    frame = _paged_frame()
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    whole = draw_binned_means(data, wrap=2, y_scale="shared", bar_scale="shared", x_titles="outer")
    pages = draw_binned_means(data, wrap=2, rows_per_figure=1, y_scale="shared", bar_scale="shared",
                              x_titles="outer")
    assert isinstance(pages, list) and len(pages) == 2
    assert [page.axes.shape for page in pages] == [(1, 2), (1, 2)]
    titles = [[ax.get_title() for ax in page.axes.flat] for page in pages]
    assert titles == [["col: a", "col: b"], ["col: c", "col: d"]]
    # Each page can be read alone: its own legend, and x titles on that page's bottom row.
    assert all(page.fig.legends for page in pages)
    assert all(ax.get_xlabel() for page in pages for ax in page.axes.flat)
    for page in pages:
        assert page.axes[0, 0].get_xlim() == pytest.approx(whole.axes[0, 0].get_xlim())
        assert page.axes[0, 0].get_ylim() == pytest.approx(whole.axes[0, 0].get_ylim())
        assert page.axes[0, 1].get_ylim() == pytest.approx(whole.axes[0, 0].get_ylim())
        assert page.bar_axes[0, 0].get_ylim() == pytest.approx(whole.bar_axes[0, 0].get_ylim())
        assert page.bar_axes[0, 1].get_ylim() == pytest.approx(whole.bar_axes[0, 0].get_ylim())
    free = draw_binned_means(data, wrap=2, rows_per_figure=1, y_scale="free", bar_scale="free")
    assert free[0].axes[0, 0].get_ylim() != pytest.approx(free[1].axes[0, 0].get_ylim())
    fixed = plot_binned_means(frame, x="x", y="y", col="col", wrap=2, rows_per_figure=1,
                              y_scale=(0, 20), bar_scale=100)
    assert isinstance(fixed, list) and len(fixed) == 2
    assert fixed[0].axes[0, 0].get_ylim() == pytest.approx((0, 20))
    assert fixed[1].axes[0, 1].get_ylim() == pytest.approx((0, 20))
    assert fixed[0].bar_axes[0, 0].get_ylim()[1] == pytest.approx(100)
    assert fixed[1].bar_axes[0, 1].get_ylim()[1] == pytest.approx(100)


def test_rows_per_figure_accepts_numpy_fixed_scales():
    data = summarize_binned_means(_paged_frame(), x="x", y="y", col="col")
    pages = draw_binned_means(data, wrap=2, rows_per_figure=1, y_scale=np.array([0.0, 20.0]),
                              bar_scale=np.float64(100))
    assert len(pages) == 2
    for page in pages:
        assert page.axes[0, 1].get_ylim() == pytest.approx((0, 20))
        assert page.bar_axes[0, 1].get_ylim()[1] == pytest.approx(100)


def test_rows_per_figure_pads_a_short_last_page():
    frame = pd.DataFrame({"x": [0, 1] * 5, "col": [c for c in "abcde" for _ in (0, 1)], "y": 0.2})
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    pages = draw_binned_means(data, wrap=3, pad_to_wrap=True, rows_per_figure=1)
    assert len(pages) == 2
    assert pages[0].axes.shape == (1, 3)
    assert pages[1].axes.shape == (1, 3)
    assert [ax.get_visible() for ax in pages[0].axes.flat] == [True, True, True]
    assert [ax.get_visible() for ax in pages[1].axes.flat] == [True, True, False]
    assert [ax.get_title() for ax in pages[0].axes.flat] == ["col: a", "col: b", "col: c"]
    assert pages[1].axes[0, 0].get_title() == "col: d"
    assert pages[1].axes[0, 1].get_title() == "col: e"


def test_rows_per_figure_rejects_an_existing_axes_and_bad_values():
    data = summarize_binned_means(_paged_frame(), x="x", y="y", col="col")
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="rows_per_figure"):
        draw_binned_means(data, ax=ax, rows_per_figure=1)
    for bad in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="rows_per_figure"):
            draw_binned_means(data, wrap=2, rows_per_figure=bad)


def _short_and_long_frame():
    """One column covers months 0-3; the other covers 0-11. Levels are shared."""
    rows = [{"x": month, "col": "early", "y": 0.1} for month in range(4)]
    rows += [{"x": month, "col": "late", "y": 0.2} for month in range(12)]
    return pd.DataFrame(rows)


def test_default_grid_shares_x_and_free_fits_each_panel():
    frame = _short_and_long_frame()
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    shared = draw_binned_means(data, wrap=2)
    early, late = shared.axes[0]
    shared_limits = early.get_xlim()
    assert early.get_xlim() == pytest.approx(late.get_xlim())
    early.set_xlim(-3, 30)
    assert late.get_xlim() == pytest.approx((-3, 30))
    assert all(visible_tick_labels(shared.fig, ax.xaxis) for ax in shared.axes[0])

    free = draw_binned_means(data, wrap=2, x_scale="free", x_titles="outer")
    early_free, late_free = free.axes[0]
    assert early_free.get_xlim()[1] < late_free.get_xlim()[1]
    assert late_free.get_xlim() == pytest.approx(shared_limits)
    # The short series still breaks where it has no values, and its ticks are its own.
    assert np.isnan(early_free.lines[0].get_ydata()).any()
    fitted = early_free.get_xlim()
    late_free.set_xlim(-3, 30)
    assert early_free.get_xlim() == pytest.approx(fitted)
    assert all(ax.get_xlabel() for ax in free.axes[0])
    assert visible_tick_labels(free.fig, early_free.xaxis)
    assert visible_tick_labels(free.fig, late_free.xaxis) != visible_tick_labels(free.fig, early_free.xaxis)

    for bad in ("fixed", (0, 12), True):
        with pytest.raises(ValueError, match="x_scale"):
            draw_binned_means(data, wrap=2, x_scale=bad)


def test_paginated_shared_x_is_the_same_on_every_page():
    rows = []
    for col, months in (("a", range(2)), ("b", range(4)), ("c", range(3)), ("d", range(8))):
        rows.extend({"x": month, "col": col, "y": 0.2} for month in months)
    frame = pd.DataFrame(rows)
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    whole = draw_binned_means(data, wrap=2, x_scale="shared")
    pages = plot_binned_means(frame, x="x", y="y", col="col", wrap=2, rows_per_figure=1, x_scale="shared")
    assert len(pages) == 2
    limits = whole.axes[0, 0].get_xlim()
    for page in pages:
        assert page.axes[0, 0].get_xlim() == pytest.approx(limits)
        assert page.axes[0, 1].get_xlim() == pytest.approx(limits)


def test_metric_styles_values_must_be_series_styles():
    with pytest.raises(TypeError, match=r"metric_styles\['a'\] must be a SeriesStyle"):
        _with_metric_styles(a="#111111")


def test_bar_parts_stack_named_columns_to_the_bin_count():
    frame = pd.DataFrame({
        "x": [0, 0, 0, 1, 1],
        "y": [0.1, 0.2, 0.3, 0.4, 0.5],
        "hit": [1.0, 0.0, 1.0, 0.0, 0.0],
    })
    data = summarize_binned_means(frame, x="x", y="y", sums=["hit"])
    data.summary["rest"] = data.summary["count"] - data.summary["hit"]
    result = draw_binned_means(
        data, bar_parts=[("hit", "Hit"), ("rest", "Rest")], legend="axes", bar_mode="total",
    )
    try:
        heights = [patch.get_height() for patch in result.bar_axes.flat[0].patches]
        assert heights == pytest.approx([2, 0, 1, 2])
        labels = [text.get_text() for text in result.axes.flat[0].get_legend().get_texts()]
        assert "Hit" in labels and "Rest" in labels
    finally:
        plt.close(result.fig)
    with pytest.raises(ValueError, match="bar part"):
        draw_binned_means(data, bar_parts=[("missing", "Missing")])


def test_rows_per_figure_keeps_a_short_last_page_the_same_size():
    frame = pd.DataFrame({
        "x": [0, 1] * 7,
        "col": [c for c in "abcdefg" for _ in (0, 1)],
        "y": 0.2,
    })
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    pages = draw_binned_means(
        data, wrap=3, rows_per_figure=2, y_scale="shared", legend="none", bar_mode="none",
    )
    try:
        assert len(pages) == 2
        assert pages[0].axes.shape == (2, 3)
        assert pages[1].axes.shape == (2, 3)
        assert pages[0].fig.get_figheight() == pages[1].fig.get_figheight()
        for page in pages:
            page.fig.canvas.draw()
        assert pages[0].axes[0, 0].get_position().height == pytest.approx(
            pages[1].axes[0, 0].get_position().height
        )
        assert [ax.get_visible() for ax in pages[1].axes.flat] == [True, False, False, False, False, False]
    finally:
        for page in pages:
            plt.close(page.fig)


def _unequal_bins(edges):
    frame = pd.DataFrame({"x": [0, 5, 10, 11, 12, 13, 15, 20], "y": [.1, .2, .3, .4, .5, .6, .7, .8]})
    return summarize_binned_means(frame, x="x", y="y", bins={"x": BinSpec.edges(edges)})


def test_interval_display_spaces_unequal_bins_equally():
    data = _unequal_bins([0, 10, 12, 20])
    numeric = draw_binned_means(data)
    np.testing.assert_allclose(numeric.axes[0, 0].lines[0].get_xdata(), [5, 11, 16])
    shown = draw_binned_means(data, x_bin_display="interval")
    ax = shown.axes[0, 0]
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, 1, 2])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), numeric.axes[0, 0].lines[0].get_ydata())
    assert ax.lines[0].get_linestyle() == "-"  # ordered bins stay a connected curve
    assert len({bar.get_width() for bar in shown.bar_axes[0, 0].patches}) == 1
    assert visible_tick_labels(shown.fig, ax.xaxis) == ["[0, 10]", "(10, 12]", "(12, 20]"]


def test_integer_range_display_labels_the_integers_in_each_bin():
    shown = draw_binned_means(_unequal_bins([0, 10, 10.5, 12, 13, 20]), x_bin_display="integer_range")
    # (10, 10.5] holds no integer, so it keeps its edges.
    assert visible_tick_labels(shown.fig, shown.axes[0, 0].xaxis) == ["0–10", "(10, 10.5]", "11–12", "13", "14–20"]


def test_edge_formatter_formats_each_number_in_bin_labels():
    frame = pd.DataFrame({"balance": [100_000, 200_000, 700_000], "y": [.1, .2, .3]})
    shown = plot_binned_means(frame, x="balance", y="y", bins={"balance": BinSpec.edges([0, 150_000, 750_000])},
                              x_bin_display="interval", x_bin_edge_formatter=lambda v: f"${v / 1e3:.0f}k")
    assert visible_tick_labels(shown.fig, shown.axes[0, 0].xaxis) == ["[$0k, $150k]", "($150k, $750k]"]
    # Integer ranges pass ints, so integer format specs work.
    months = draw_binned_means(_unequal_bins([0, 10, 12]), x_bin_display="integer_range",
                               x_bin_edge_formatter=lambda v: f"{v:d}m")
    assert visible_tick_labels(months.fig, months.axes[0, 0].xaxis) == ["0m–10m", "11m–12m"]


def test_bin_display_works_across_pages_with_free_x():
    frame = pd.DataFrame({"x": [1, 11, 15, 1, 11, 19], "col": list("aabbcc"), "y": .2})
    data = summarize_binned_means(frame, x="x", y="y", col="col", bins={"x": BinSpec.edges([0, 10, 12, 20])})
    pages = draw_binned_means(data, wrap=2, rows_per_figure=1, x_scale="free", x_bin_display="interval")
    assert len(pages) == 2
    first, second = pages[0].axes[0]
    assert first.get_xlim()[1] < second.get_xlim()[1]  # "a" has no observations in its last bin
    assert visible_tick_labels(pages[1].fig, pages[1].axes[0, 0].xaxis)[-1] == "(12, 20]"


def test_bin_display_needs_interval_bins_and_valid_options():
    frame = pd.DataFrame({"x": [0, 5, 10], "y": [.1, .2, .3]})
    for data in (summarize_binned_means(frame, x="x", y="y"),
                 summarize_binned_means(frame, x="x", y="y", bins={"x": BinSpec.round(5)})):
        with pytest.raises(ValueError, match="needs interval x bins"):
            draw_binned_means(data, x_bin_display="interval")
    binned = _unequal_bins([0, 10, 20])
    with pytest.raises(ValueError, match="x_bin_display must be"):
        draw_binned_means(binned, x_bin_display="edges")
    with pytest.raises(ValueError, match="x_bin_edge_formatter needs"):
        draw_binned_means(binned, x_bin_edge_formatter=str)
    with pytest.raises(TypeError, match="callable"):
        draw_binned_means(binned, x_bin_display="interval", x_bin_edge_formatter="{:g}")


def test_y_bottom_pins_the_low_end_and_keeps_the_fitted_top():
    data = summarize_binned_means(_paged_frame(), x="x", y="y", col="col")
    top = draw_binned_means(data, wrap=2).axes[0, 0].get_ylim()[1]
    pinned = draw_binned_means(data, wrap=2, y_bottom=0)
    assert all(ax.get_ylim() == pytest.approx((0, top)) for ax in pinned.axes.flat)
    free = draw_binned_means(data, wrap=2, y_scale="free")
    free_pinned = draw_binned_means(data, wrap=2, y_scale="free", y_bottom=0)
    for fitted, ax in zip(free.axes.flat, free_pinned.axes.flat):
        assert ax.get_ylim() == pytest.approx((0, fitted.get_ylim()[1]))
    # Every mean is below 20, so the top moves one unit above the bottom.
    assert draw_binned_means(data, wrap=2, y_bottom=20).axes[0, 0].get_ylim() == pytest.approx((20, 21))
    with pytest.raises(ValueError, match="fixed y_scale"):
        draw_binned_means(data, wrap=2, y_scale=(0, 1), y_bottom=0)
    for bad in (True, float("nan"), np.inf, "0"):
        with pytest.raises(ValueError, match="y_bottom must be"):
            draw_binned_means(data, wrap=2, y_bottom=bad)


def test_y_bottom_holds_on_every_page():
    frame = _paged_frame()
    data = summarize_binned_means(frame, x="x", y="y", col="col")
    expected = draw_binned_means(data, wrap=2, y_bottom=0).axes[0, 0].get_ylim()
    pages = plot_binned_means(frame, x="x", y="y", col="col", wrap=2, rows_per_figure=1, y_bottom=0)
    assert all(ax.get_ylim() == pytest.approx(expected) for page in pages for ax in page.axes.flat)
    free = draw_binned_means(data, wrap=2, rows_per_figure=1, y_scale="free", y_bottom=0)
    assert all(ax.get_ylim()[0] == 0 for page in free for ax in page.axes.flat)


@pytest.mark.parametrize("panel_count", [4, 7])
def test_paged_panels_keep_the_full_page_layout_without_overlap(panel_count):
    def draw_pages(count):
        frame = pd.DataFrame({
            "x": [0, 1] * count,
            "col": [c for c in "abcdefg"[:count] for _ in (0, 1)],
            "y": [0.2, 0.4] * count,
        })
        data = summarize_binned_means(frame, x="x", y="y", col="col")
        return draw_binned_means(data, wrap=3, rows_per_figure=2, title="Paged")

    pages = draw_pages(panel_count)
    full = draw_pages(6)[0]
    try:
        for page in [*pages, full]:
            page.fig.savefig(BytesIO())
        expected = [ax.get_position().bounds for ax in full.axes.flat]
        for page in pages:
            assert [ax.get_position().bounds for ax in page.axes.flat] == pytest.approx(expected)
            renderer = page.fig.canvas.get_renderer()
            boxes = []
            for ax, twin in zip(page.axes.flat, page.bar_axes.flat):
                if ax.get_visible():
                    boxes.append(Bbox.union([ax.get_tightbbox(renderer), twin.get_tightbbox(renderer)]))
            for first, second in combinations(boxes, 2):
                assert not first.overlaps(second)
    finally:
        for page in [*pages, full]:
            plt.close(page.fig)
