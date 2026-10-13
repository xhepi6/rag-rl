from pathlib import Path

from pipeline.cli import DEFAULT_OUT, main
from pipeline.store import manifest_path
from tests.conftest import make_pdf, make_zip, two_column_page


def _usb(tmp_path: Path) -> Path:
    src = tmp_path / "usb"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    return src


def test_default_out_is_repo_data():
    assert DEFAULT_OUT == Path(__file__).resolve().parent.parent / "data"


def test_process_then_report(tmp_path, capsys):
    out = tmp_path / "data"
    assert main(["process", "--source", str(_usb(tmp_path)), "--out", str(out), "--workers", "1"]) == 0
    assert manifest_path(out).exists()
    assert "1981-04-01" in capsys.readouterr().out

    assert main(["report", "--out", str(out)]) == 0
    assert "1981" in capsys.readouterr().out


def test_process_missing_source(tmp_path, capsys):
    assert main(["process", "--source", str(tmp_path / "nope"), "--out", str(tmp_path / "d")]) == 1
    assert "not found" in capsys.readouterr().out


def test_process_years_without_matches(tmp_path, capsys):
    code = main(["process", "--source", str(_usb(tmp_path)), "--out", str(tmp_path / "d"),
                 "--years", "1999"])
    assert code == 0
    assert "No PDFs" in capsys.readouterr().out


def test_report_without_manifest(tmp_path, capsys):
    assert main(["report", "--out", str(tmp_path / "d")]) == 0
    assert "No manifest" in capsys.readouterr().out
