from pathlib import Path

import pytest

from rbsa.config import RunConfig, load_config
from rbsa.loaders import TableFormat

EXAMPLE_PATH: Path = Path(__file__).parents[1] / "config" / "example.yaml"


def test_example_config_is_loaded() -> None:
    config: RunConfig = load_config(path=EXAMPLE_PATH)

    assert list(config.data.funds) == ["Fund A", "Fund B"]
    assert config.data.funds["Fund B"].path == Path("data/raw/fund_b.xlsx")
    assert config.data.funds["Fund B"].format == TableFormat(
        file_type="xlsx",
        date_column="Date",
        price_columns={"NAV": "Fund B"},
        header_row=2,
        footer_rows=1,
    )
    assert list(config.data.indices.format.price_columns.values()) == ["large", "mid", "small"]
    assert config.model.ftol == 1e-12
    assert config.analysis.windows == {"1M": 21, "1Y": 252, "3Y": 756, "5Y": 1260}
    assert config.validation.market_move_threshold == 0.001
    assert config.validation.jump_threshold == 0.10


def test_skip_rows_list_becomes_tuple(tmp_path: Path) -> None:
    path: Path = _write_changed_example(
        folder=tmp_path, old="header_row: 2", new="skip_rows: [1, 2]"
    )

    config: RunConfig = load_config(path=path)

    assert config.data.funds["Fund B"].format.skip_rows == (1, 2)


@pytest.mark.parametrize(
    argnames=("old", "new", "message"),
    argvalues=[
        pytest.param("windows:", "windos:", "Unknown keys .*windos", id="unknown key"),
        pytest.param("jump_threshold: 0.10", "", "Missing keys .*jump_threshold", id="missing key"),
        pytest.param("ftol: 1.0e-12", "ftol: 1e-12", "model.ftol.*1.0e-12", id="ftol as text"),
        pytest.param("ftol: 1.0e-12", "ftol: 0", "model.ftol.*positive", id="zero ftol"),
        pytest.param("1Y: 252", "1Y: 0", "windows.1Y.*positive", id="zero window"),
        pytest.param("1Y: 252", "1Y: 1.5", "windows.1Y.*whole number", id="fractional window"),
        pytest.param("file_type: xlsx", "file_type: pdf", "file_type.*pdf", id="file type"),
        pytest.param("NAV: Fund A", "NAV: Fund X", "Fund A.*Fund X", id="alias mismatch"),
    ],
)
def test_rejects_broken_config(tmp_path: Path, old: str, new: str, message: str) -> None:
    path: Path = _write_changed_example(folder=tmp_path, old=old, new=new)

    with pytest.raises(ValueError, match=message):
        load_config(path=path)


def test_rejects_empty_file(tmp_path: Path) -> None:
    path: Path = tmp_path / "config.yaml"
    path.write_text(data="", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty mapping"):
        load_config(path=path)


def _write_changed_example(folder: Path, old: str, new: str) -> Path:
    text: str = EXAMPLE_PATH.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path: Path = folder / "config.yaml"
    path.write_text(data=text.replace(old, new), encoding="utf-8")
    return path
