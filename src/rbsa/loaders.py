from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

ColumnKey = str | int


@dataclass(frozen=True)
class TableFormat:
    """Describes how to read a table of dated prices from a CSV or Excel file."""

    file_type: Literal["csv", "xlsx"]
    date_column: ColumnKey
    price_columns: dict[ColumnKey, str]
    header_row: int | None = 0
    skip_rows: tuple[int, ...] = ()
    footer_rows: int = 0
    separator: str = ","
    decimal: str = "."
    date_format: str | None = None


def load_prices(path: Path, table_format: TableFormat) -> pd.DataFrame:
    """Load prices as a float DataFrame indexed by ascending dates."""
    table: pd.DataFrame = _read_table(path=path, table_format=table_format)
    _check_columns(table=table, table_format=table_format, path=path)

    dates: pd.DatetimeIndex = pd.DatetimeIndex(
        data=pd.to_datetime(arg=table[table_format.date_column], format=table_format.date_format),
        name="date",
    )
    prices: pd.DataFrame = (
        table[list(table_format.price_columns)]
        .rename(columns=table_format.price_columns)
        .astype(float)
        .set_axis(labels=dates, axis="index")
        .sort_index()
    )
    return prices


def _read_table(path: Path, table_format: TableFormat) -> pd.DataFrame:
    if table_format.file_type == "csv":
        return pd.read_csv(
            filepath_or_buffer=path,
            sep=table_format.separator,
            decimal=table_format.decimal,
            header=table_format.header_row,
            skiprows=list(table_format.skip_rows),
            skipfooter=table_format.footer_rows,
            skipinitialspace=True,
            engine="python",
        )
    return pd.read_excel(
        io=path,
        header=table_format.header_row,
        skiprows=list(table_format.skip_rows),
        skipfooter=table_format.footer_rows,
    )


def _check_columns(table: pd.DataFrame, table_format: TableFormat, path: Path) -> None:
    required: list[ColumnKey] = [table_format.date_column, *table_format.price_columns]
    missing: list[ColumnKey] = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(
            f"Columns {missing} not found in {path.name}. Available: {list(table.columns)}"
        )
