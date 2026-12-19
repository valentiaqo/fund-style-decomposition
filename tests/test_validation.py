import numpy as np
import pandas as pd

from rbsa.validation import (
    Severity,
    ValidationReport,
    validate_calendar,
    validate_prices,
    validate_returns,
)


def _table(data: dict[str, list[float]], dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame(data=data, index=pd.DatetimeIndex(data=dates))


def test_clean_prices_have_no_issues() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [100.0, 101.0, 102.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert report.issues == ()
    assert not report.has_errors


def test_duplicate_dates_are_an_error() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [100.0, 101.0, 101.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-03"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert [issue.check for issue in report.issues] == ["duplicate_dates"]
    assert report.issues[0].severity is Severity.ERROR
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"),)
    assert report.has_errors


def test_zero_and_negative_prices_are_an_error() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [100.0, 0.0, -5.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert [issue.check for issue in report.issues] == ["non_positive_prices"]
    assert report.issues[0].severity is Severity.ERROR
    assert report.issues[0].column == "fund"
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"), pd.Timestamp("2026-11-04"))


def test_column_without_prices_is_an_error() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [100.0, 101.0], "small": [np.nan, np.nan]},
        dates=["2026-11-02", "2026-11-03"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert [issue.check for issue in report.issues] == ["missing_prices"]
    assert report.issues[0].severity is Severity.ERROR
    assert report.issues[0].column == "small"


def test_gap_inside_series_is_a_warning() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [100.0, np.nan, 102.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert [issue.check for issue in report.issues] == ["missing_prices"]
    assert report.issues[0].severity is Severity.WARNING
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"),)
    assert not report.has_errors


def test_missing_before_first_price_is_only_info() -> None:
    prices: pd.DataFrame = _table(
        data={"fund": [np.nan, np.nan, 102.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04"],
    )

    report: ValidationReport = validate_prices(prices=prices)

    assert [issue.check for issue in report.issues] == ["missing_before_start"]
    assert report.issues[0].severity is Severity.INFO
    assert len(report.issues[0].dates) == 2
    assert not report.has_errors


def test_calendar_reports_dates_missing_on_either_side() -> None:
    fund: pd.DataFrame = _table(
        data={"fund": [100.0, 101.0, 102.0, 103.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-06"],
    )
    indices: pd.DataFrame = _table(
        data={"large": [1000.0, 1001.0, 1002.0, 1003.0]},
        dates=["2026-11-02", "2026-11-04", "2026-11-05", "2026-11-06"],
    )

    report: ValidationReport = validate_calendar(fund_prices=fund, index_prices=indices)

    assert [issue.check for issue in report.issues] == [
        "fund_dates_without_index",
        "index_dates_without_fund",
    ]
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"),)
    assert report.issues[1].dates == (pd.Timestamp("2026-11-05"),)
    assert all(issue.severity is Severity.WARNING for issue in report.issues)


def test_calendar_ignores_dates_outside_common_period() -> None:
    fund: pd.DataFrame = _table(
        data={"fund": [101.0, 102.0, 103.0]},
        dates=["2026-11-03", "2026-11-04", "2026-11-05"],
    )
    indices: pd.DataFrame = _table(
        data={"large": [1000.0, 1001.0, 1002.0, 1003.0, 1004.0]},
        dates=["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"],
    )

    report: ValidationReport = validate_calendar(fund_prices=fund, index_prices=indices)

    assert report.issues == ()


def test_zero_fund_return_on_moving_market_is_stale() -> None:
    dates: pd.DatetimeIndex = pd.DatetimeIndex(data=["2026-11-03", "2026-11-04"])
    fund_returns: pd.Series = pd.Series(data=[0.0, 0.004], index=dates, name="fund")
    index_returns: pd.DataFrame = pd.DataFrame(
        data={"large": [0.012, 0.005], "small": [-0.003, 0.002]},
        index=dates,
    )

    report: ValidationReport = validate_returns(
        fund_returns=fund_returns,
        index_returns=index_returns,
    )

    assert [issue.check for issue in report.issues] == ["stale_prices"]
    assert report.issues[0].column == "fund"
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"),)


def test_zero_fund_return_on_quiet_market_is_not_stale() -> None:
    dates: pd.DatetimeIndex = pd.DatetimeIndex(data=["2026-11-03", "2026-11-04"])
    fund_returns: pd.Series = pd.Series(data=[0.0, 0.004], index=dates, name="fund")
    index_returns: pd.DataFrame = pd.DataFrame(
        data={"large": [0.0005, 0.005], "small": [-0.0002, 0.002]},
        index=dates,
    )

    report: ValidationReport = validate_returns(
        fund_returns=fund_returns,
        index_returns=index_returns,
    )

    assert report.issues == ()


def test_jumps_are_reported_for_fund_and_indices() -> None:
    dates: pd.DatetimeIndex = pd.DatetimeIndex(data=["2026-11-03", "2026-11-04"])
    fund_returns: pd.Series = pd.Series(data=[-0.15, 0.004], index=dates, name="fund")
    index_returns: pd.DataFrame = pd.DataFrame(
        data={"large": [-0.02, 0.005], "small": [-0.01, 0.12]},
        index=dates,
    )

    report: ValidationReport = validate_returns(
        fund_returns=fund_returns,
        index_returns=index_returns,
    )

    assert [(issue.check, issue.column) for issue in report.issues] == [
        ("return_jumps", "fund"),
        ("return_jumps", "small"),
    ]
    assert report.issues[0].dates == (pd.Timestamp("2026-11-03"),)
    assert report.issues[1].dates == (pd.Timestamp("2026-11-04"),)
    assert not report.has_errors
