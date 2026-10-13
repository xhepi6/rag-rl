from pipeline.sources import find_sources, read_bytes
from tests.conftest import make_zip


def test_finds_pdfs_in_zips_and_folder(tmp_path):
    make_zip(tmp_path / "RV-1981.zip", {
        "RV-19810402.pdf": b"b",
        "RV-19810401.pdf": b"a",
    })
    (tmp_path / "RV-19820105.pdf").write_bytes(b"c")

    sources, warnings = find_sources(tmp_path)

    assert [s.issue_date for s in sources] == ["1981-04-01", "1981-04-02", "1982-01-05"]
    assert warnings == []
    zipped, loose = sources[0], sources[2]
    assert zipped.member == "RV-19810401.pdf"
    assert zipped.label == "RV-1981.zip:RV-19810401.pdf"
    assert zipped.year == 1981
    assert zipped.size == 1
    assert loose.member is None
    assert loose.label == "RV-19820105.pdf"


def test_reads_bytes_from_zip_and_folder(tmp_path):
    make_zip(tmp_path / "RV-1981.zip", {"RV-19810401.pdf": b"from-zip"})
    (tmp_path / "RV-19820105.pdf").write_bytes(b"from-folder")
    sources, _ = find_sources(tmp_path)
    assert [read_bytes(s) for s in sources] == [b"from-zip", b"from-folder"]


def test_skips_junk_with_warnings(tmp_path):
    make_zip(tmp_path / "RV-1981.zip", {
        "RV-19810401.pdf": b"a",
        "__MACOSX/._RV-19810401.pdf": b"junk",
        "notes.txt": b"junk",
        "RV-19810231.pdf": b"bad date",
    })
    sources, warnings = find_sources(tmp_path)
    assert [s.issue_date for s in sources] == ["1981-04-01"]
    assert len(warnings) == 2  # notes.txt and the impossible date; __MACOSX is silent


def test_duplicate_dates_keep_first_and_warn(tmp_path):
    make_zip(tmp_path / "RV-1981.zip", {"RV-19810401.pdf": b"zip"})
    (tmp_path / "RV-19810401.pdf").write_bytes(b"loose")
    sources, warnings = find_sources(tmp_path)
    assert len(sources) == 1
    assert read_bytes(sources[0]) == b"zip"  # zips are scanned before loose files
    assert any("duplicate" in w for w in warnings)


def test_year_filter(tmp_path):
    make_zip(tmp_path / "RV-1981.zip", {"RV-19810401.pdf": b"a"})
    make_zip(tmp_path / "RV-1987.zip", {"RV-19870103.pdf": b"b"})
    sources, _ = find_sources(tmp_path, years={1987})
    assert [s.issue_date for s in sources] == ["1987-01-03"]


def test_empty_member_is_kept(tmp_path):
    make_zip(tmp_path / "RV-1987.zip", {"RV-19870103.pdf": b""})
    sources, _ = find_sources(tmp_path)
    assert sources[0].size == 0
