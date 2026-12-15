from dataclasses import dataclass

import pandas as pd

from rbsa.models.base import StyleResult
from rbsa.models.sharpe import DEFAULT_FTOL, fit_sharpe


@dataclass(frozen=True)
class RollingResult:
    """Sharpe model results for each window, indexed by the window's last date."""

    weights: pd.DataFrame
    selection_return: pd.Series
    r_squared: pd.Series
    window: int


def rolling_sharpe(
    fund_returns: pd.Series,
    index_returns: pd.DataFrame,
    window: int,
    ftol: float = DEFAULT_FTOL,
) -> RollingResult:
    """Fit the Sharpe model on every window of `window` consecutive observations."""
    if window > len(fund_returns):
        raise ValueError(f"Window of {window} is longer than the {len(fund_returns)} returns.")

    end_dates: pd.Index = fund_returns.index[window - 1 :]
    results: list[StyleResult] = []
    for end in range(window, len(fund_returns) + 1):
        try:
            result: StyleResult = fit_sharpe(
                fund_returns=fund_returns.iloc[end - window : end],
                index_returns=index_returns.iloc[end - window : end],
                ftol=ftol,
            )
        except RuntimeError as error:
            end_date: pd.Timestamp = fund_returns.index[end - 1]
            raise RuntimeError(f"Window ending {end_date.date()}: {error}") from error
        results.append(result)

    return RollingResult(
        weights=pd.DataFrame(data=[result.weights for result in results], index=end_dates),
        selection_return=pd.Series(
            data=[result.selection_return for result in results],
            index=end_dates,
            name="selection_return",
        ),
        r_squared=pd.Series(
            data=[result.r_squared for result in results],
            index=end_dates,
            name="r_squared",
        ),
        window=window,
    )
