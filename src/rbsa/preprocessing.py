import logging

import pandas as pd

logger: logging.Logger = logging.getLogger(__name__)


def align_prices(fund_prices: pd.DataFrame, index_prices: pd.DataFrame) -> pd.DataFrame:
    """Join fund and index prices on common dates and drop rows with missing prices."""
    joined: pd.DataFrame = fund_prices.join(other=index_prices, how="inner")
    aligned: pd.DataFrame = joined.dropna(how="any")
    logger.info(
        "Aligned prices: %d fund dates, %d common dates, %d kept without missing values.",
        len(fund_prices),
        len(joined),
        len(aligned),
    )
    return aligned


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert prices to simple daily returns; the first date has no return and is dropped."""
    return prices.pct_change(fill_method=None).iloc[1:]
