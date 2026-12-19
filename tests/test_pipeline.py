from pathlib import Path

import numpy as np
import pytest

from rbsa.config import RunConfig
from rbsa.pipeline import FundResult, RunResult, run_pipeline


def test_run_goes_from_price_files_to_reference_weights(reference_config: RunConfig) -> None:
    result: RunResult = run_pipeline(config=reference_config)

    fund_a: FundResult = result.funds["Fund A"]
    fund_b: FundResult = result.funds["Fund B"]
    np.testing.assert_allclose(
        actual=fund_a.full_period.weights, desired=[0.5959, 0.2963, 0.1078], atol=1e-4
    )
    np.testing.assert_allclose(
        actual=fund_b.full_period.weights, desired=[0.0, 1.0, 0.0], atol=1e-6
    )
    assert len(fund_a.rolling["6D"].weights) == 5


def test_window_longer_than_history_is_skipped(
    reference_config: RunConfig, caplog: pytest.LogCaptureFixture
) -> None:
    result: RunResult = run_pipeline(config=reference_config)

    assert list(result.funds["Fund A"].rolling) == ["6D"]
    assert "Fund A: window 20D needs 20 days, only 10 available" in caplog.text


def test_every_stage_has_a_quality_check(reference_config: RunConfig) -> None:
    result: RunResult = run_pipeline(config=reference_config)

    assert [(check.source, check.stage) for check in result.quality_checks] == [
        ("Indices", "prices"),
        ("Fund A", "prices"),
        ("Fund A", "calendar"),
        ("Fund A", "returns"),
        ("Fund B", "prices"),
        ("Fund B", "calendar"),
        ("Fund B", "returns"),
    ]


def test_fund_with_price_errors_is_skipped_but_reported(reference_config: RunConfig) -> None:
    _replace_in_file(path=reference_config.data.funds["Fund A"].path, old="99.27", new="0.0")

    result: RunResult = run_pipeline(config=reference_config)

    assert list(result.funds) == ["Fund B"]
    failed: list[str] = [check.source for check in result.quality_checks if check.report.has_errors]
    assert failed == ["Fund A"]


def test_index_price_errors_stop_the_run(reference_config: RunConfig) -> None:
    _replace_in_file(path=reference_config.data.indices.path, old="989.03", new="-1.0")

    with pytest.raises(ValueError, match="Index prices have errors: 1 prices are zero or negative"):
        run_pipeline(config=reference_config)


def _replace_in_file(path: Path, old: str, new: str) -> None:
    text: str = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path.write_text(data=text.replace(old, new), encoding="utf-8")
