from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from rbsa.loaders import TableFormat

SUPPORTED_FILE_TYPES: tuple[str, ...] = ("csv", "xlsx")


@dataclass(frozen=True)
class SourceConfig:
    """Where a price file is and how to read it."""

    path: Path
    format: TableFormat


@dataclass(frozen=True)
class DataConfig:
    """Price sources: one file with all indices and one file per fund."""

    indices: SourceConfig
    funds: dict[str, SourceConfig]


@dataclass(frozen=True)
class ModelConfig:
    """Optimizer settings."""

    ftol: float


@dataclass(frozen=True)
class AnalysisConfig:
    """Rolling window lengths in trading days, by name."""

    windows: dict[str, int]


@dataclass(frozen=True)
class ValidationConfig:
    """Thresholds for the data quality checks."""

    market_move_threshold: float
    jump_threshold: float


@dataclass(frozen=True)
class RunConfig:
    """All parameters of one run."""

    data: DataConfig
    model: ModelConfig
    analysis: AnalysisConfig
    validation: ValidationConfig


def load_config(path: Path) -> RunConfig:
    """Read a YAML file and return a checked run configuration."""
    with path.open(encoding="utf-8") as file:
        raw: object = yaml.safe_load(stream=file)

    root: dict[str, Any] = _check_section(section=raw, config_type=RunConfig, name="config")
    return RunConfig(
        data=_build_data(section=root["data"]),
        model=_build_model(section=root["model"]),
        analysis=_build_analysis(section=root["analysis"]),
        validation=_build_validation(section=root["validation"]),
    )


def _build_data(section: object) -> DataConfig:
    values: dict[str, Any] = _check_section(section=section, config_type=DataConfig, name="data")
    funds: dict[str, Any] = _check_mapping(section=values["funds"], name="data.funds")
    return DataConfig(
        indices=_build_source(section=values["indices"], name="data.indices"),
        funds={
            fund_name: _build_fund_source(section=source, fund_name=fund_name)
            for fund_name, source in funds.items()
        },
    )


def _build_fund_source(section: object, fund_name: str) -> SourceConfig:
    name: str = f"data.funds.{fund_name}"
    source: SourceConfig = _build_source(section=section, name=name)
    output_columns: list[str] = list(source.format.price_columns.values())
    if output_columns != [fund_name]:
        raise ValueError(
            f"'{name}.format.price_columns' must map one column to '{fund_name}', "
            f"got {output_columns}."
        )
    return source


def _build_source(section: object, name: str) -> SourceConfig:
    values: dict[str, Any] = _check_section(section=section, config_type=SourceConfig, name=name)
    return SourceConfig(
        path=Path(values["path"]),
        format=_build_format(section=values["format"], name=f"{name}.format"),
    )


def _build_format(section: object, name: str) -> TableFormat:
    values: dict[str, Any] = _check_section(section=section, config_type=TableFormat, name=name)
    if values["file_type"] not in SUPPORTED_FILE_TYPES:
        raise ValueError(
            f"'{name}.file_type' must be one of {list(SUPPORTED_FILE_TYPES)}, "
            f"got {values['file_type']!r}."
        )
    _check_mapping(section=values["price_columns"], name=f"{name}.price_columns")
    skip_rows: tuple[int, ...] = tuple(values.get("skip_rows", ()))
    return TableFormat(**{**values, "skip_rows": skip_rows})


def _build_model(section: object) -> ModelConfig:
    values: dict[str, Any] = _check_section(section=section, config_type=ModelConfig, name="model")
    return ModelConfig(ftol=_check_positive_number(value=values["ftol"], name="model.ftol"))


def _build_analysis(section: object) -> AnalysisConfig:
    values: dict[str, Any] = _check_section(
        section=section, config_type=AnalysisConfig, name="analysis"
    )
    windows: dict[str, Any] = _check_mapping(section=values["windows"], name="analysis.windows")
    for window_name, days in windows.items():
        if not isinstance(days, int) or days <= 0:
            raise ValueError(
                f"'analysis.windows.{window_name}' must be a positive whole number of days, "
                f"got {days!r}."
            )
    return AnalysisConfig(windows=windows)


def _build_validation(section: object) -> ValidationConfig:
    values: dict[str, Any] = _check_section(
        section=section, config_type=ValidationConfig, name="validation"
    )
    return ValidationConfig(
        market_move_threshold=_check_positive_number(
            value=values["market_move_threshold"], name="validation.market_move_threshold"
        ),
        jump_threshold=_check_positive_number(
            value=values["jump_threshold"], name="validation.jump_threshold"
        ),
    )


def _check_section(section: object, config_type: type[Any], name: str) -> dict[str, Any]:
    values: dict[str, Any] = _check_mapping(section=section, name=name)
    allowed: list[str] = [field.name for field in fields(config_type)]
    required: list[str] = [field.name for field in fields(config_type) if field.default is MISSING]

    unknown: list[str] = [key for key in values if key not in allowed]
    if unknown:
        raise ValueError(f"Unknown keys {unknown} in '{name}'. Allowed: {allowed}.")
    missing: list[str] = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Missing keys {missing} in '{name}'.")
    return values


def _check_mapping(section: object, name: str) -> dict[str, Any]:
    if not isinstance(section, Mapping) or not section:
        raise ValueError(f"'{name}' must be a non-empty mapping.")
    return dict(section)


def _check_positive_number(value: object, name: str) -> float:
    if not isinstance(value, int | float) or value <= 0:
        raise ValueError(
            f"'{name}' must be a positive number, got {value!r}. "
            "In YAML, scientific notation needs a decimal point: 1.0e-12."
        )
    return float(value)
