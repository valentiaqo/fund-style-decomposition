from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StyleResult:
    """Result of a returns-based style model.

    selection_return is the mean residual: the fund's average return above
    a passive mix of the indices with the same weights (Sharpe, 1992).
    """

    weights: pd.Series
    selection_return: float
    r_squared: float
    residuals: pd.Series
    model_name: str
