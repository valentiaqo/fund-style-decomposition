from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StyleResult:
    """Result of a returns-based style model."""

    weights: pd.Series
    alpha: float
    r_squared: float
    residuals: pd.Series
    model_name: str