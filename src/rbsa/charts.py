from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from rbsa.analysis.rolling import RollingResult
from rbsa.pipeline import RunResult

SERIES_COLORS: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
TEXT_COLOR: str = "#191919"
MUTED_COLOR: str = "#666666"
GRID_COLOR: str = "#e7e7e7"
FIGURE_SIZE: tuple[float, float] = (9.0, 6.0)
DPI: int = 200


def save_charts(result: RunResult, charts_dir: Path) -> None:
    """Save one chart per fund and rolling window as a PNG file."""
    charts_dir.mkdir()
    for fund_name, fund in result.funds.items():
        for window_name, rolling in fund.rolling.items():
            figure: Figure = style_chart(
                rolling=rolling, fund_name=fund_name, window_name=window_name
            )
            file_name: str = f"{fund_name}_{window_name}.png".lower().replace(" ", "_")
            figure.savefig(fname=charts_dir / file_name, dpi=DPI)


def style_chart(rolling: RollingResult, fund_name: str, window_name: str) -> Figure:
    """Draw style weights as stacked areas with R² below on the same time axis."""
    figure: Figure = Figure(figsize=FIGURE_SIZE, layout="constrained")
    axes = figure.subplots(nrows=2, sharex=True, height_ratios=[3, 1])
    weights_axes: Axes = axes[0]
    r_squared_axes: Axes = axes[1]

    _draw_weights(axes=weights_axes, weights=rolling.weights)
    _draw_r_squared(axes=r_squared_axes, r_squared=rolling.r_squared)
    figure.suptitle(
        t=f"{fund_name}: style weights, {window_name} window ({rolling.window} trading days)",
        color=TEXT_COLOR,
        fontweight="bold",
    )
    r_squared_axes.set_xlabel(xlabel="Last day of the window", color=MUTED_COLOR)
    return figure


def _draw_weights(axes: Axes, weights: pd.DataFrame) -> None:
    axes.stackplot(
        weights.index,
        weights.to_numpy().T,
        labels=[str(column) for column in weights.columns],
        colors=SERIES_COLORS,
        edgecolor="white",
        linewidth=0.5,
    )
    axes.set_ylim(bottom=0.0, top=1.0)
    axes.margins(x=0.0)
    axes.yaxis.set_major_formatter(formatter=PercentFormatter(xmax=1.0))
    axes.set_ylabel(ylabel="Weight", color=MUTED_COLOR)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncols=len(weights.columns),
        frameon=False,
        labelcolor=TEXT_COLOR,
    )
    _style_axes(axes=axes)


def _draw_r_squared(axes: Axes, r_squared: pd.Series) -> None:
    axes.plot(r_squared.index, r_squared.to_numpy(), color=MUTED_COLOR, linewidth=1.5)
    axes.set_ylabel(ylabel="R²", color=MUTED_COLOR)
    axes.grid(visible=True, axis="y", color=GRID_COLOR, linewidth=0.8)
    _style_axes(axes=axes)


def _style_axes(axes: Axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GRID_COLOR)
    axes.tick_params(colors=MUTED_COLOR)
