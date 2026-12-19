from pathlib import Path

import pandas as pd
import pytest

from rbsa.config import (
    AnalysisConfig,
    DataConfig,
    ModelConfig,
    RunConfig,
    SourceConfig,
    ValidationConfig,
)
from rbsa.loaders import TableFormat

PRICE_COLUMNS: list[str] = ["fund", "large", "mid", "small"]
REFERENCE_PRICES: list[tuple[float, float, float, float]] = [
    (100.00, 1000.00, 1000.00, 1000.00),
    (99.67, 992.12, 1013.56, 981.34),
    (99.27, 989.03, 1003.30, 979.11),
    (98.80, 983.55, 996.99, 984.47),
    (98.76, 985.06, 993.07, 980.85),
    (99.43, 989.97, 1000.86, 996.48),
    (99.18, 985.71, 1002.48, 986.77),
    (99.57, 993.33, 996.69, 1001.23),
    (97.05, 967.28, 973.40, 988.44),
    (96.21, 961.61, 961.67, 979.94),
    (95.78, 952.00, 960.19, 985.69),
]


@pytest.fixture
def reference_prices() -> pd.DataFrame:
    return pd.DataFrame(
        data=REFERENCE_PRICES,
        columns=PRICE_COLUMNS,
        index=pd.bdate_range(start="2026-11-02", periods=11, name="date"),
    )


@pytest.fixture
def reference_returns(reference_prices: pd.DataFrame) -> pd.DataFrame:
    return reference_prices.pct_change(fill_method=None).iloc[1:]


@pytest.fixture
def reference_config(reference_prices: pd.DataFrame, tmp_path: Path) -> RunConfig:
    """Config with price files on disk: Fund A is the reference fund, Fund B copies mid."""
    return RunConfig(
        data=DataConfig(
            indices=_save_source(
                prices=reference_prices[["large", "mid", "small"]], path=tmp_path / "indices.csv"
            ),
            funds={
                "Fund A": _save_source(
                    prices=reference_prices[["fund"]].set_axis(labels=["Fund A"], axis="columns"),
                    path=tmp_path / "fund_a.csv",
                ),
                "Fund B": _save_source(
                    prices=reference_prices[["mid"]].set_axis(labels=["Fund B"], axis="columns"),
                    path=tmp_path / "fund_b.csv",
                ),
            },
        ),
        model=ModelConfig(ftol=1e-12),
        analysis=AnalysisConfig(windows={"6D": 6, "20D": 20}),
        validation=ValidationConfig(market_move_threshold=0.001, jump_threshold=0.10),
    )


def _save_source(prices: pd.DataFrame, path: Path) -> SourceConfig:
    prices.to_csv(path_or_buf=path)
    return SourceConfig(
        path=path,
        format=TableFormat(
            file_type="csv",
            date_column="date",
            price_columns={column: column for column in prices.columns},
        ),
    )
