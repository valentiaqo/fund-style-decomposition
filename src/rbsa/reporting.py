import json
import logging
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from rbsa.charts import save_charts
from rbsa.pipeline import RunResult

FULL_PERIOD_NAME: str = "full"
RUN_ID_FORMAT: str = "%Y-%m-%d_%H%M%S"

WEIGHTS_COLUMNS: list[str] = ["fund", "window", "date", "index", "weight"]
METRICS_COLUMNS: list[str] = ["fund", "window", "days", "date", "selection_return", "r_squared"]
QUALITY_COLUMNS: list[str] = ["source", "stage", "check", "severity", "column", "date"]

logger: logging.Logger = logging.getLogger(__name__)


def save_run(result: RunResult, config_path: Path, results_dir: Path) -> Path:
    """Write result tables, charts, a copy of the config and run metadata to a new folder."""
    created_at: datetime = datetime.now()
    run_dir: Path = results_dir / created_at.strftime(RUN_ID_FORMAT)
    run_dir.mkdir(parents=True)

    weights_table(result=result).to_csv(path_or_buf=run_dir / "weights.csv", index=False)
    metrics_table(result=result).to_csv(path_or_buf=run_dir / "metrics.csv", index=False)
    quality_table(result=result).to_csv(path_or_buf=run_dir / "quality.csv", index=False)
    save_charts(result=result, charts_dir=run_dir / "charts")
    shutil.copyfile(src=config_path, dst=run_dir / "config.yaml")
    _write_run_info(path=run_dir / "run_info.json", created_at=created_at)

    logger.info("Results saved to %s", run_dir)
    return run_dir


def weights_table(result: RunResult) -> pd.DataFrame:
    """One row per fund, window, window end date and index."""
    parts: list[pd.DataFrame] = []
    for fund_name, fund in result.funds.items():
        last_date: pd.Timestamp = fund.full_period.residuals.index.max()
        full_period: pd.DataFrame = pd.DataFrame(data=[fund.full_period.weights], index=[last_date])
        wide_tables: dict[str, pd.DataFrame] = {FULL_PERIOD_NAME: full_period} | {
            window_name: rolling.weights for window_name, rolling in fund.rolling.items()
        }
        for window_name, wide in wide_tables.items():
            long: pd.DataFrame = (
                wide.rename_axis(index="date")
                .reset_index()
                .melt(id_vars="date", var_name="index", value_name="weight")
            )
            parts.append(long.assign(fund=fund_name, window=window_name))
    return _concat(parts=parts, columns=WEIGHTS_COLUMNS)


def metrics_table(result: RunResult) -> pd.DataFrame:
    """One row per fund, window and window end date."""
    parts: list[pd.DataFrame] = []
    for fund_name, fund in result.funds.items():
        residuals: pd.Series = fund.full_period.residuals
        parts.append(
            pd.DataFrame(
                data={
                    "fund": fund_name,
                    "window": FULL_PERIOD_NAME,
                    "days": len(residuals),
                    "date": [residuals.index.max()],
                    "selection_return": fund.full_period.selection_return,
                    "r_squared": fund.full_period.r_squared,
                }
            )
        )
        for window_name, rolling in fund.rolling.items():
            parts.append(
                pd.DataFrame(
                    data={
                        "fund": fund_name,
                        "window": window_name,
                        "days": rolling.window,
                        "date": rolling.r_squared.index,
                        "selection_return": rolling.selection_return.to_numpy(),
                        "r_squared": rolling.r_squared.to_numpy(),
                    }
                )
            )
    return _concat(parts=parts, columns=METRICS_COLUMNS)


def quality_table(result: RunResult) -> pd.DataFrame:
    """One row per validation issue and date; issues without dates get one empty date."""
    rows: list[dict[str, object]] = [
        {
            "source": check.source,
            "stage": check.stage,
            "check": issue.check,
            "severity": issue.severity.value,
            "column": issue.column,
            "date": date,
        }
        for check in result.quality_checks
        for issue in check.report.issues
        for date in issue.dates or (None,)
    ]
    return pd.DataFrame(data=rows, columns=QUALITY_COLUMNS)


def _concat(parts: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(objs=parts, ignore_index=True)[columns]


def _write_run_info(path: Path, created_at: datetime) -> None:
    changes: str | None = _run_git("status", "--porcelain")
    run_info: dict[str, object] = {
        "created_at": created_at.isoformat(timespec="seconds"),
        "git_commit": _run_git("rev-parse", "HEAD"),
        "uncommitted_changes": None if changes is None else bool(changes),
        "python": platform.python_version(),
    }
    path.write_text(data=json.dumps(obj=run_info, indent=2) + "\n", encoding="utf-8")


def _run_git(*arguments: str) -> str | None:
    try:
        completed: subprocess.CompletedProcess[str] = subprocess.run(
            args=["git", *arguments], capture_output=True, text=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        logger.warning("Git information is not available: %s", error)
        return None
    return completed.stdout.strip()
