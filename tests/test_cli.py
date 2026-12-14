from pathlib import Path

from pipeline.cli import DEFAULT_OUT, main
from pipeline.store import manifest_path
from tests.conftest import make_pdf, make_zip, two_column_page


def _archive(tmp_path: Path) -> Path:
    src = tmp_path / "archive"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    return src


def test_default_out_is_repo_data():
    assert DEFAULT_OUT == Path(__file__).resolve().parent.parent / "data"


def test_process_then_report(tmp_path, capsys):
    out = tmp_path / "data"
    assert main(["process", "--source", str(_archive(tmp_path)), "--out", str(out), "--workers", "1"]) == 0
    assert manifest_path(out).exists()
    assert "1981-04-01" in capsys.readouterr().out

    assert main(["report", "--out", str(out)]) == 0
    assert "1981" in capsys.readouterr().out


def test_process_missing_source(tmp_path, capsys):
    assert main(["process", "--source", str(tmp_path / "nope"), "--out", str(tmp_path / "d")]) == 1
    assert "not found" in capsys.readouterr().out


def test_process_years_without_matches(tmp_path, capsys):
    code = main(["process", "--source", str(_archive(tmp_path)), "--out", str(tmp_path / "d"),
                 "--years", "1999"])
    assert code == 0
    assert "No PDFs" in capsys.readouterr().out


def test_report_without_manifest(tmp_path, capsys):
    assert main(["report", "--out", str(tmp_path / "d")]) == 0
    assert "No manifest" in capsys.readouterr().out


def test_redirected_cp1252_stdout_does_not_crash(tmp_path, monkeypatch):
    import io
    import sys

    src = _archive(tmp_path)
    make_zip(src / "RV-1982.zip", {"shënimeł.txt": b"x"})  # warning text with a non-cp1252 char
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252", errors="strict"))

    code = main(["process", "--source", str(src), "--out", str(tmp_path / "d"), "--workers", "1"])
    sys.stdout.flush()
    assert code == 0
    assert b"1981-04-01" in buffer.getvalue()


def test_keyboard_interrupt_exits_130(tmp_path, monkeypatch, capsys):
    import pipeline.cli as cli

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", interrupted)
    code = main(["process", "--source", str(_archive(tmp_path)), "--out", str(tmp_path / "d")])
    assert code == 130
    assert "re-run" in capsys.readouterr().out


def test_process_v2_flag(tmp_path, capsys):
    from pipeline.cli import main
    from pipeline.store import issue_path, read_issue
    from tests.conftest import make_pdf, make_zip, two_column_page

    src = tmp_path / "archive"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    out = tmp_path / "v2"
    assert main(["process", "--source", str(src), "--out", str(out), "--workers", "1",
                 "--chunking", "v2"]) == 0
    assert read_issue(issue_path(out, "1981-04-01"))[0]["chunk_id"].endswith("-c000")
