import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from rbsa.config import RunConfig
from rbsa.pipeline import QualityCheck, RunResult, run_pipeline
from rbsa.reporting import metrics_table, quality_table, save_run, weights_table
from rbsa.validation import Severity, ValidationIssue, ValidationReport


def test_weights_table_has_one_row_per_index(reference_config: RunConfig) -> None:
    table: pd.DataFrame = weights_table(result=run_pipeline(config=reference_config))

    assert list(table.columns) == ["fund", "window", "date", "index", "weight"]
    assert table.groupby(by=["fund", "window"]).size().to_dict() == {
        ("Fund A", "6D"): 15,
        ("Fund A", "full"): 3,
        ("Fund B", "6D"): 15,
        ("Fund B", "full"): 3,
    }
    sums: pd.Series = table.groupby(by=["fund", "window", "date"])["weight"].sum()
    assert sums.to_numpy() == pytest.approx(1.0)


def test_metrics_table_has_one_row_per_window(reference_config: RunConfig) -> None:
    table: pd.DataFrame = metrics_table(result=run_pipeline(config=reference_config))

    fund_a: pd.DataFrame = table[table["fund"] == "Fund A"]
    assert list(fund_a["window"]) == ["full", "6D", "6D", "6D", "6D", "6D"]
    assert list(fund_a["days"]) == [10, 6, 6, 6, 6, 6]
    assert fund_a["date"].iloc[0] == pd.Timestamp("2026-11-16")
    assert fund_a["selection_return"].iloc[0] == pytest.approx(-3.27e-05, abs=1e-7)
    assert fund_a["r_squared"].iloc[0] == pytest.approx(0.9904, abs=1e-4)


def test_quality_table_has_one_row_per_date_and_keeps_issues_without_dates() -> None:
    report: ValidationReport = ValidationReport(
        issues=(
            ValidationIssue(
                check="stale_prices",
                severity=Severity.WARNING,
                column="Fund A",
                message="2 days",
                dates=(pd.Timestamp("2026-11-03"), pd.Timestamp("2026-11-04")),
            ),
            ValidationIssue(
                check="missing_prices",
                severity=Severity.ERROR,
                column="Fund A",
                message="no prices",
            ),
        )
    )
    check: QualityCheck = QualityCheck(source="Fund A", stage="returns", report=report)

    table: pd.DataFrame = quality_table(result=RunResult(quality_checks=(check,), funds={}))

    assert list(table["check"]) == ["stale_prices", "stale_prices", "missing_prices"]
    assert list(table["severity"]) == ["warning", "warning", "error"]
    assert list(table["date"].isna()) == [False, False, True]


def test_save_run_writes_all_files(reference_config: RunConfig, tmp_path: Path) -> None:
    config_path: Path = tmp_path / "my_config.yaml"
    config_path.write_text(data="model: test\n", encoding="utf-8")

    run_dir: Path = save_run(
        result=run_pipeline(config=reference_config),
        config_path=config_path,
        results_dir=tmp_path / "results",
    )

    saved: list[str] = sorted(
        str(path.relative_to(run_dir)) for path in run_dir.rglob("*") if path.is_file()
    )
    assert saved == [
        "charts/fund_a_6d.png",
        "charts/fund_b_6d.png",
        "config.yaml",
        "metrics.csv",
        "quality.csv",
        "run_info.json",
        "weights.csv",
    ]
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == "model: test\n"
    assert len(pd.read_csv(filepath_or_buffer=run_dir / "weights.csv")) == 36


def test_run_without_git_is_saved_with_empty_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_git(**kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr("rbsa.reporting.subprocess.run", missing_git)
    config_path: Path = tmp_path / "config.yaml"
    config_path.touch()

    run_dir: Path = save_run(
        result=RunResult(quality_checks=(), funds={}),
        config_path=config_path,
        results_dir=tmp_path / "results",
    )

    run_info: dict[str, object] = json.loads(s=(run_dir / "run_info.json").read_text())
    assert run_info["git_commit"] is None
    assert run_info["uncommitted_changes"] is None
