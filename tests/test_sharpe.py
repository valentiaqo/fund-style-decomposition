import numpy as np
import pandas as pd
import pytest

from rbsa.models.base import StyleResult
from rbsa.models.sharpe import fit_sharpe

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
INDEX_NAMES: list[str] = ["large", "mid", "small"]


@pytest.fixture
def reference_returns() -> pd.DataFrame:
    prices: pd.DataFrame = pd.DataFrame(
        data=REFERENCE_PRICES,
        columns=PRICE_COLUMNS,
        index=pd.bdate_range(start="2026-11-02", periods=11),
    )
    return prices.pct_change(fill_method=None).iloc[1:]


def test_matches_reference_solution(reference_returns: pd.DataFrame) -> None:
    result: StyleResult = fit_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
    )

    np.testing.assert_allclose(actual=result.weights, desired=[0.5959, 0.2963, 0.1078], atol=1e-4)
    assert result.selection_return == pytest.approx(-3.27e-05, abs=1e-7)
    assert result.r_squared == pytest.approx(0.9904, abs=1e-4)


def test_weights_are_non_negative_and_sum_to_one(reference_returns: pd.DataFrame) -> None:
    result: StyleResult = fit_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
    )

    assert (result.weights >= 0).all()
    assert result.weights.sum() == pytest.approx(1.0)


def test_fund_copying_one_index_gets_full_weight_on_it(reference_returns: pd.DataFrame) -> None:
    result: StyleResult = fit_sharpe(
        fund_returns=reference_returns["mid"],
        index_returns=reference_returns[INDEX_NAMES],
    )

    np.testing.assert_allclose(actual=result.weights, desired=[0.0, 1.0, 0.0], atol=1e-6)
    assert result.r_squared == pytest.approx(1.0)
    assert result.selection_return == pytest.approx(0.0, abs=1e-10)


def test_rejects_different_dates(reference_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="identical dates"):
        fit_sharpe(
            fund_returns=reference_returns["fund"].iloc[1:],
            index_returns=reference_returns[INDEX_NAMES],
        )


def test_rejects_missing_values(reference_returns: pd.DataFrame) -> None:
    fund_with_gap: pd.Series = reference_returns["fund"].copy()
    fund_with_gap.iloc[3] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        fit_sharpe(fund_returns=fund_with_gap, index_returns=reference_returns[INDEX_NAMES])


def test_rejects_fewer_observations_than_indices(reference_returns: pd.DataFrame) -> None:
    short: pd.DataFrame = reference_returns.iloc[:3]

    with pytest.raises(ValueError, match="more observations"):
        fit_sharpe(fund_returns=short["fund"], index_returns=short[INDEX_NAMES])
