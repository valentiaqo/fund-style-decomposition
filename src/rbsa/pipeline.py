import logging
from dataclasses import dataclass

import pandas as pd

from rbsa.analysis.rolling import RollingResult, rolling_sharpe
from rbsa.config import RunConfig
from rbsa.loaders import load_prices
from rbsa.models.base import StyleResult
from rbsa.models.sharpe import fit_sharpe
from rbsa.preprocessing import align_prices, to_returns
from rbsa.validation import (
    ValidationReport,
    validate_calendar,
    validate_prices,
    validate_returns,
)

INDICES_NAME: str = "Indices"

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QualityCheck:
    """Validation report for one source at one stage of the run."""

    source: str
    stage: str
    report: ValidationReport


@dataclass(frozen=True)
class FundResult:
    """Sharpe results of one fund: the full period and every rolling window by name."""

    full_period: StyleResult
    rolling: dict[str, RollingResult]


@dataclass(frozen=True)
class RunResult:
    """Everything one run produced. Funds with price errors have checks but no results."""

    quality_checks: tuple[QualityCheck, ...]
    funds: dict[str, FundResult]


def run_pipeline(config: RunConfig) -> RunResult:
    """Load, validate and analyse every fund from the configuration."""
    index_prices: pd.DataFrame = load_prices(
        path=config.data.indices.path,
        table_format=config.data.indices.format,
    )
    index_report: ValidationReport = validate_prices(prices=index_prices)
    if index_report.has_errors:
        messages: str = " ".join(issue.message for issue in index_report.issues)
        raise ValueError(f"Index prices have errors: {messages}")

    checks: list[QualityCheck] = [
        QualityCheck(source=INDICES_NAME, stage="prices", report=index_report)
    ]
    funds: dict[str, FundResult] = {}
    for fund_name, source in config.data.funds.items():
        fund_prices: pd.DataFrame = load_prices(path=source.path, table_format=source.format)
        price_report: ValidationReport = validate_prices(prices=fund_prices)
        checks.append(QualityCheck(source=fund_name, stage="prices", report=price_report))
        if price_report.has_errors:
            logger.error("%s: prices have errors, skipping the fund.", fund_name)
            continue

        calendar_report: ValidationReport = validate_calendar(
            fund_prices=fund_prices,
            index_prices=index_prices,
        )
        checks.append(QualityCheck(source=fund_name, stage="calendar", report=calendar_report))

        returns: pd.DataFrame = to_returns(
            prices=align_prices(fund_prices=fund_prices, index_prices=index_prices)
        )
        fund_returns: pd.Series = returns[fund_name]
        index_returns: pd.DataFrame = returns[list(index_prices.columns)]
        returns_report: ValidationReport = validate_returns(
            fund_returns=fund_returns,
            index_returns=index_returns,
            market_move_threshold=config.validation.market_move_threshold,
            jump_threshold=config.validation.jump_threshold,
        )
        checks.append(QualityCheck(source=fund_name, stage="returns", report=returns_report))

        funds[fund_name] = _analyse_fund(
            fund_returns=fund_returns,
            index_returns=index_returns,
            windows=config.analysis.windows,
            ftol=config.model.ftol,
        )
    return RunResult(quality_checks=tuple(checks), funds=funds)


def _analyse_fund(
    fund_returns: pd.Series,
    index_returns: pd.DataFrame,
    windows: dict[str, int],
    ftol: float,
) -> FundResult:
    rolling: dict[str, RollingResult] = {}
    for window_name, window in windows.items():
        if window > len(fund_returns):
            logger.warning(
                "%s: window %s needs %d days, only %d available, skipping the window.",
                fund_returns.name,
                window_name,
                window,
                len(fund_returns),
            )
            continue
        rolling[window_name] = rolling_sharpe(
            fund_returns=fund_returns,
            index_returns=index_returns,
            window=window,
            ftol=ftol,
        )
    return FundResult(
        full_period=fit_sharpe(fund_returns=fund_returns, index_returns=index_returns, ftol=ftol),
        rolling=rolling,
    )
