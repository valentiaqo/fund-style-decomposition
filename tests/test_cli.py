from pathlib import Path

import pytest
import yaml

from rbsa.cli import main
from rbsa.config import RunConfig, SourceConfig


@pytest.fixture
def config_path(reference_config: RunConfig, tmp_path: Path) -> Path:
    """The reference configuration saved as a YAML file."""
    content: dict[str, object] = {
        "data": {
            "indices": _source_to_yaml(source=reference_config.data.indices),
            "funds": {
                fund_name: _source_to_yaml(source=source)
                for fund_name, source in reference_config.data.funds.items()
            },
        },
        "model": {"ftol": 1.0e-12},
        "analysis": {"windows": {"6D": 6}},
        "validation": {"market_move_threshold": 0.001, "jump_threshold": 0.10},
    }
    path: Path = tmp_path / "config.yaml"
    path.write_text(data=yaml.safe_dump(data=content), encoding="utf-8")
    return path


def test_run_prints_summary_and_saves_results(
    config_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir: Path = tmp_path / "results"

    exit_code: int = main(arguments=["--config", str(config_path), "--output", str(results_dir)])

    output: str = capsys.readouterr().out
    run_dirs: list[Path] = list(results_dir.iterdir())
    assert exit_code == 0
    assert "Fund A: large 59.59%, mid 29.63%, small 10.78%" in output
    assert "Fund B:" in output
    assert len(run_dirs) == 1
    assert f"Results saved to {run_dirs[0]}" in output


def test_missing_config_file_gives_short_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code: int = main(arguments=["--config", str(tmp_path / "missing.yaml")])

    errors: str = capsys.readouterr().err
    assert exit_code == 1
    assert errors.startswith("Error:")
    assert "missing.yaml" in errors


def test_broken_yaml_gives_short_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path: Path = tmp_path / "broken.yaml"
    path.write_text(data="data: [1\n", encoding="utf-8")

    exit_code: int = main(arguments=["--config", str(path)])

    assert exit_code == 1
    assert capsys.readouterr().err.startswith("Error:")


def test_config_argument_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(arguments=[])

    assert raised.value.code == 2
    assert "--config" in capsys.readouterr().err


def _source_to_yaml(source: SourceConfig) -> dict[str, object]:
    return {
        "path": str(source.path),
        "format": {
            "file_type": source.format.file_type,
            "date_column": source.format.date_column,
            "price_columns": source.format.price_columns,
        },
    }
