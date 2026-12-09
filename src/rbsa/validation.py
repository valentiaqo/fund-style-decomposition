from dataclasses import dataclass
from enum import Enum

import pandas as pd

DEFAULT_MARKET_MOVE_THRESHOLD: float = 0.001
DEFAULT_JUMP_THRESHOLD: float = 0.10


class Severity(Enum):
    """How serious a data issue is."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ValidationIssue:
    """One problem found in the data."""

    check: str
    severity: Severity
    column: str | None
    message: str
    dates: tuple[pd.Timestamp, ...] = ()


@dataclass(frozen=True)
class ValidationReport:
    """All issues found by the validation checks."""

    issues: tuple[ValidationIssue, ...]

    @property
    def has_errors(self) -> bool:
        return any(issue.severity is Severity.ERROR for issue in self.issues)


def validate_prices(prices: pd.DataFrame) -> ValidationReport:
    """Check a price table from the loader and collect all issues found."""
    issues: list[ValidationIssue] = _check_duplicate_dates(prices=prices)
    for column in prices.columns:
        series: pd.Series = prices[column]
        issues.extend(_check_non_positive_prices(series=series))
        issues.extend(_check_missing_prices(series=series))
    return ValidationReport(issues=tuple(issues))


def validate_calendar(
    fund_prices: pd.DataFrame,
    index_prices: pd.DataFrame,
) -> ValidationReport:
    """Compare fund and index dates within the period where both have prices."""
    fund_dates: pd.DatetimeIndex = fund_prices.dropna(how="any").index
    index_dates: pd.DatetimeIndex = index_prices.dropna(how="any").index
    start: pd.Timestamp = max(fund_dates.min(), index_dates.min())
    end: pd.Timestamp = min(fund_dates.max(), index_dates.max())

    fund_in_period: pd.DatetimeIndex = fund_dates[(fund_dates >= start) & (fund_dates <= end)]
    index_in_period: pd.DatetimeIndex = index_dates[(index_dates >= start) & (index_dates <= end)]

    issues: list[ValidationIssue] = []
    only_fund: pd.DatetimeIndex = fund_in_period.difference(other=index_in_period)
    if not only_fund.empty:
        issues.append(
            ValidationIssue(
                check="fund_dates_without_index",
                severity=Severity.WARNING,
                column=None,
                message=f"{len(only_fund)} fund dates have no index prices.",
                dates=tuple(only_fund),
            )
        )
    only_index: pd.DatetimeIndex = index_in_period.difference(other=fund_in_period)
    if not only_index.empty:
        issues.append(
            ValidationIssue(
                check="index_dates_without_fund",
                severity=Severity.WARNING,
                column=None,
                message=f"{len(only_index)} index dates have no fund price.",
                dates=tuple(only_index),
            )
        )
    return ValidationReport(issues=tuple(issues))


def validate_returns(
    fund_returns: pd.Series,
    index_returns: pd.DataFrame,
    market_move_threshold: float = DEFAULT_MARKET_MOVE_THRESHOLD,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
) -> ValidationReport:
    """Look for stale fund prices and extreme returns in aligned daily returns."""
    issues: list[ValidationIssue] = _check_stale_prices(
        fund_returns=fund_returns,
        index_returns=index_returns,
        market_move_threshold=market_move_threshold,
    )
    issues.extend(_check_jumps(series=fund_returns, jump_threshold=jump_threshold))
    for column in index_returns.columns:
        issues.extend(_check_jumps(series=index_returns[column], jump_threshold=jump_threshold))
    return ValidationReport(issues=tuple(issues))


def _check_duplicate_dates(prices: pd.DataFrame) -> list[ValidationIssue]:
    duplicates: pd.Index = prices.index[prices.index.duplicated()].unique()
    if duplicates.empty:
        return []
    return [
        ValidationIssue(
            check="duplicate_dates",
            severity=Severity.ERROR,
            column=None,
            message=f"{len(duplicates)} dates appear more than once.",
            dates=tuple(duplicates),
        )
    ]


def _check_non_positive_prices(series: pd.Series) -> list[ValidationIssue]:
    bad_dates: pd.Index = series.index[series <= 0]
    if bad_dates.empty:
        return []
    return [
        ValidationIssue(
            check="non_positive_prices",
            severity=Severity.ERROR,
            column=str(series.name),
            message=f"{len(bad_dates)} prices are zero or negative.",
            dates=tuple(bad_dates),
        )
    ]


def _check_missing_prices(series: pd.Series) -> list[ValidationIssue]:
    first_valid: pd.Timestamp | None = series.first_valid_index()
    if first_valid is None:
        return [
            ValidationIssue(
                check="missing_prices",
                severity=Severity.ERROR,
                column=str(series.name),
                message="The column has no prices at all.",
            )
        ]

    missing: pd.Series = series.isna()
    before_start: pd.Index = series.index[missing & (series.index < first_valid)]
    inside: pd.Index = series.index[missing & (series.index > first_valid)]

    issues: list[ValidationIssue] = []
    if not before_start.empty:
        issues.append(
            ValidationIssue(
                check="missing_before_start",
                severity=Severity.INFO,
                column=str(series.name),
                message=f"No prices before {first_valid.date()}: {len(before_start)} dates.",
                dates=tuple(before_start),
            )
        )
    if not inside.empty:
        issues.append(
            ValidationIssue(
                check="missing_prices",
                severity=Severity.WARNING,
                column=str(series.name),
                message=f"{len(inside)} prices are missing after the first price.",
                dates=tuple(inside),
            )
        )
    return issues


def _check_stale_prices(
    fund_returns: pd.Series,
    index_returns: pd.DataFrame,
    market_move_threshold: float,
) -> list[ValidationIssue]:
    market_moved: pd.Series = index_returns.abs().max(axis="columns") > market_move_threshold
    stale_dates: pd.Index = fund_returns.index[(fund_returns == 0) & market_moved]
    if stale_dates.empty:
        return []
    return [
        ValidationIssue(
            check="stale_prices",
            severity=Severity.WARNING,
            column=str(fund_returns.name),
            message=f"{len(stale_dates)} days with zero fund return while the market moved.",
            dates=tuple(stale_dates),
        )
    ]


def _check_jumps(series: pd.Series, jump_threshold: float) -> list[ValidationIssue]:
    jump_dates: pd.Index = series.index[series.abs() > jump_threshold]
    if jump_dates.empty:
        return []
    return [
        ValidationIssue(
            check="return_jumps",
            severity=Severity.WARNING,
            column=str(series.name),
            message=f"{len(jump_dates)} returns above {jump_threshold:.0%} in absolute value.",
            dates=tuple(jump_dates),
        )
    ]
