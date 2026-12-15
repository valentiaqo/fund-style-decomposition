import numpy as np
import pandas as pd
import pytest

from rbsa.analysis.rolling import RollingResult, rolling_sharpe
from rbsa.models.base import StyleResult
from rbsa.models.sharpe import fit_sharpe

INDEX_NAMES: list[str] = ["large", "mid", "small"]


def test_one_result_per_window_labelled_by_last_date(reference_returns: pd.DataFrame) -> None:
    rolling: RollingResult = rolling_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
        window=6,
    )

    assert len(rolling.weights) == 5
    assert rolling.weights.index.equals(reference_returns.index[5:])
    assert rolling.selection_return.index.equals(rolling.weights.index)
    assert rolling.r_squared.index.equals(rolling.weights.index)
    assert list(rolling.weights.columns) == INDEX_NAMES
    assert rolling.window == 6


def test_full_length_window_matches_reference_solution(reference_returns: pd.DataFrame) -> None:
    rolling: RollingResult = rolling_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
        window=10,
    )

    np.testing.assert_allclose(
        actual=rolling.weights.iloc[0], desired=[0.5959, 0.2963, 0.1078], atol=1e-4
    )
    assert rolling.selection_return.iloc[0] == pytest.approx(-3.27e-05, abs=1e-7)
    assert rolling.r_squared.iloc[0] == pytest.approx(0.9904, abs=1e-4)


def test_each_window_matches_direct_fit_on_same_days(reference_returns: pd.DataFrame) -> None:
    rolling: RollingResult = rolling_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
        window=6,
    )
    last_window: pd.DataFrame = reference_returns.iloc[-6:]
    direct: StyleResult = fit_sharpe(
        fund_returns=last_window["fund"],
        index_returns=last_window[INDEX_NAMES],
    )

    np.testing.assert_allclose(actual=rolling.weights.iloc[-1], desired=direct.weights)
    assert rolling.selection_return.iloc[-1] == pytest.approx(direct.selection_return)
    assert rolling.r_squared.iloc[-1] == pytest.approx(direct.r_squared)


def test_weights_are_non_negative_and_sum_to_one_in_every_window(
    reference_returns: pd.DataFrame,
) -> None:
    rolling: RollingResult = rolling_sharpe(
        fund_returns=reference_returns["fund"],
        index_returns=reference_returns[INDEX_NAMES],
        window=6,
    )

    assert (rolling.weights >= 0).all().all()
    np.testing.assert_allclose(actual=rolling.weights.sum(axis="columns"), desired=1.0)


def test_rejects_window_longer_than_data(reference_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="longer than"):
        rolling_sharpe(
            fund_returns=reference_returns["fund"],
            index_returns=reference_returns[INDEX_NAMES],
            window=11,
        )


def test_optimizer_failure_names_the_window(
    reference_returns: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_fit(**kwargs: object) -> StyleResult:
        raise RuntimeError("did not converge")

    monkeypatch.setattr("rbsa.analysis.rolling.fit_sharpe", failing_fit)

    with pytest.raises(RuntimeError, match="Window ending 2026-11-10: did not converge"):
        rolling_sharpe(
            fund_returns=reference_returns["fund"],
            index_returns=reference_returns[INDEX_NAMES],
            window=6,
        )
