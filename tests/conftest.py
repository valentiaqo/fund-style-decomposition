import pandas as pd
import pytest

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


@pytest.fixture
def reference_returns() -> pd.DataFrame:
    prices: pd.DataFrame = pd.DataFrame(
        data=REFERENCE_PRICES,
        columns=PRICE_COLUMNS,
        index=pd.bdate_range(start="2026-11-02", periods=11),
    )
    return prices.pct_change(fill_method=None).iloc[1:]
