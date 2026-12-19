import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize

from rbsa.models.base import StyleResult

DEFAULT_FTOL: float = 1e-12
MODEL_NAME: str = "sharpe"


def fit_sharpe(
    fund_returns: pd.Series,
    index_returns: pd.DataFrame,
    ftol: float = DEFAULT_FTOL,
) -> StyleResult:
    """Fit Sharpe's style model: weights are non-negative and sum to one."""
    _validate_inputs(fund_returns=fund_returns, index_returns=index_returns)

    y: np.ndarray = fund_returns.to_numpy(dtype=float)
    x: np.ndarray = index_returns.to_numpy(dtype=float)
    n_indices: int = x.shape[1]
    fund_variance: float = float(np.var(y, ddof=1))

    def unexplained_variance_share(weights: np.ndarray) -> float:
        residuals: np.ndarray = y - x @ weights
        return float(np.var(residuals, ddof=1)) / fund_variance

    optimization: OptimizeResult = minimize(
        fun=unexplained_variance_share,
        x0=np.full(shape=n_indices, fill_value=1.0 / n_indices),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_indices,
        constraints=[{"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}],
        options={"ftol": ftol},
    )
    if not optimization.success:
        raise RuntimeError(f"Sharpe optimization did not converge: {optimization.message}")

    weights: pd.Series = pd.Series(data=optimization.x, index=index_returns.columns, name="weight")
    residuals: pd.Series = pd.Series(
        data=y - x @ optimization.x, index=fund_returns.index, name="residual"
    )
    selection_return: float = float(residuals.mean())
    sse: float = float(((residuals - selection_return) ** 2).sum())
    sst: float = float(((fund_returns - fund_returns.mean()) ** 2).sum())

    return StyleResult(
        weights=weights,
        selection_return=selection_return,
        r_squared=1.0 - sse / sst,
        residuals=residuals,
        model_name=MODEL_NAME,
    )


def _validate_inputs(fund_returns: pd.Series, index_returns: pd.DataFrame) -> None:
    if not fund_returns.index.equals(index_returns.index):
        raise ValueError("Fund and index returns must have identical dates.")
    if fund_returns.isna().any() or index_returns.isna().to_numpy().any():
        raise ValueError("Returns must not contain NaN values.")
    if len(fund_returns) <= index_returns.shape[1]:
        raise ValueError("Need more observations than indices.")
