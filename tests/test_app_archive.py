"""Browsing the archive: on this day, one issue page by page, the page scans. No paid calls
except the scan downloads, which are rate limited and capped per day."""

import pytest
from fastapi.testclient import TestClient

from app.archive import headlines
from app.config import Settings
from app.main import create_app
from pipeline.fts import build
from pipeline.pages import page_key
from pipeline.store import issue_path, write_issue
from tests.fakes import FakeS3

ISSUES = {
    "1965-10-16": ["ORGAN I LIDHJES SOCIALISTE Vjeti XXI Nr. 2353",           # masthead, no headline
                   "MESAZHI I KRYETARIT TITO\nBeograd, 15 tetor (Tanjug) - Kryetari",
                   "MESAZHI I KRYETARIT TITO\nvazhdimi i lajmit"],              # same article, continued
    "1981-10-16": ["FADIL HOXHA PRITI XHABERIN\nBeograd, 15 tetor - Anëtari",
                   "Beograd, 15 tetor\nnjë rresht pa titull",
                   "MBLEDHJA E KËSHILLIT EKZEKUTIV\nSipas kumtesës"],
    "1981-10-17": ["TJETËR DITË\nteksti"],
}


def _chunk(date, i, text, page=1):
    return {"chunk_id": f"{date}-p{page}-c{i:03d}", "issue_date": date, "page": page,
            "bbox": [0, 0, 1, 1], "text_clean": text}


@pytest.fixture
def archive(tmp_path):
    for date, texts in ISSUES.items():
        chunks = [_chunk(date, i, t) for i, t in enumerate(texts)]
        chunks.append(_chunk(date, 99, "Sporti", page=12))
        write_issue(issue_path(tmp_path, date), chunks)
    build(tmp_path, sorted(ISSUES))
    s3 = FakeS3()

    def make(**kw):
        kw.setdefault("pages_bucket", "pages")
        settings = Settings(_env_file=None, openrouter_api_key="k", fts_path=tmp_path / "fts.sqlite", **kw)
        return TestClient(create_app(settings, client_factory=lambda: None, s3_factory=lambda: s3),
                          follow_redirects=False)

    return make, s3


def test_headlines_are_the_capitalised_first_lines_once_each():
    chunks = [{"text": t} for t in ISSUES["1965-10-16"] + ISSUES["1981-10-16"]]
    assert headlines(chunks) == ["MESAZHI I KRYETARIT TITO", "FADIL HOXHA PRITI XHABERIN",
                                 "MBLEDHJA E KËSHILLIT EKZEKUTIV"]
    assert headlines(chunks, limit=1) == ["MESAZHI I KRYETARIT TITO"]
    assert headlines([{"text": "I\nshkurt"}, {"text": "X" * 300 + "\nshumë i gjatë"}]) == []


@pytest.mark.parametrize("masthead", [
    "ORGAN I LIDHJES SOCIALISTE TË POPULLIT PUNUES\nteksti",
    "E MËRKURË 16 TETOR 1985 PRISHTINË\nteksti",
    "E SHTUNË 16 TETOR 1976 ÇMIMI 1,5 DIN.\nteksti",
    "KRYETARI TITO $\nteksti",  # too short to be a title on its own
])
def test_mastheads_and_fragments_are_not_headlines(masthead):
    assert headlines([{"text": masthead}]) == []


@pytest.mark.parametrize("title", ["UNIVERSITETI I PRISHTINËS FESTON", "ORGANIZATA E PUNËS SË BASHKUAR",
                                   "PLANI PËR VITIN 1981 U REALIZUA"])
def test_titles_that_only_resemble_the_masthead_are_kept(title):
    assert headlines([{"text": title + "\nteksti"}]) == [title]


def test_words_split_across_lines_are_joined():
    assert headlines([{"text": "MINISTRI MBËRRITI NË BEO- GRAD\nteksti"}]) == ["MINISTRI MBËRRITI NË BEOGRAD"]


def test_headline_punctuation_from_ocr_is_trimmed():
    assert headlines([{"text": "“E PËRDITSHMJA GJERMANE PËR DUBAJN”...\nteksti"}]) == [
        "E PËRDITSHMJA GJERMANE PËR DUBAJN"]


def test_on_this_day_lists_every_year_with_front_page_headlines(archive):
    make, s3 = archive
    r = make().get("/today", params={"month": 10, "day": 16})
    assert r.status_code == 200
    assert r.json() == {"month": 10, "day": 16, "issues": [
        {"date": "1965-10-16", "headlines": ["MESAZHI I KRYETARIT TITO"]},
        {"date": "1981-10-16", "headlines": ["FADIL HOXHA PRITI XHABERIN", "MBLEDHJA E KËSHILLIT EKZEKUTIV"]},
    ]}
    assert s3.calls == []  # free: the keyword index only


def test_on_this_day_is_read_once_per_day(archive, monkeypatch):
    from pipeline import fts
    make, _ = archive
    reads = []
    real = fts.issues_on_day
    monkeypatch.setattr(fts, "issues_on_day", lambda *a: reads.append(a) or real(*a))
    tc = make()
    first = tc.get("/today", params={"month": 10, "day": 16}).json()
    assert tc.get("/today", params={"month": 10, "day": 16}).json() == first
    tc.get("/today", params={"month": 10, "day": 17})
    assert len(reads) == 2


@pytest.mark.parametrize("params", [{"month": 13, "day": 1}, {"month": 2, "day": 30},
                                    {"month": 4, "day": 31}, {"month": 1}])
def test_on_this_day_rejects_impossible_days(archive, params):
    make, _ = archive
    assert make().get("/today", params=params).status_code == 422


def test_february_29_is_a_valid_day(archive):
    make, _ = archive
    assert make().get("/today", params={"month": 2, "day": 29}).json()["issues"] == []


def test_an_issue_has_its_page_count_and_neighbours(archive):
    make, _ = archive
    assert make().get("/issue/1981-10-16").json() == {
        "date": "1981-10-16", "pages": 12, "prev": "1965-10-16", "next": "1981-10-17"}


def test_a_day_without_an_issue_points_to_the_nearest_ones(archive):
    make, _ = archive
    assert make().get("/issue/1970-01-01").json() == {
        "date": "1970-01-01", "pages": 0, "prev": "1965-10-16", "next": "1981-10-16"}


@pytest.mark.parametrize("date", ["1981-13-01", "1981-02-30", "19811016", "1944-12-31", "1991-01-01",
                                  "..%2Fhealth"])
def test_bad_dates_are_rejected(archive, date):
    make, _ = archive
    assert make().get(f"/issue/{date}").status_code in (404, 422)
    assert make().get(f"/scan/{date}/1").status_code in (404, 422)


def test_a_scan_redirects_to_a_short_lived_signed_url(archive):
    make, s3 = archive
    r = make().get("/scan/1981-10-16/3")
    assert r.status_code == 307
    assert page_key("1981-10-16", 3) in r.headers["location"]
    assert "X-Amz-Signature" in r.headers["location"]
    assert "max-age" in r.headers["cache-control"]
    assert s3.calls == []  # signing is local; the browser's download is the only S3 request


@pytest.mark.parametrize("path", ["/scan/1981-10-16/13", "/scan/1981-10-16/0", "/scan/1970-01-01/1"])
def test_pages_outside_an_issue_are_404(archive, path):
    make, _ = archive
    assert make().get(path).status_code in (404, 422)


def test_scans_are_rate_limited_per_client(archive):
    make, _ = archive
    tc = make(scan_rate_per_minute=2)
    get = lambda ip: tc.get("/scan/1981-10-16/1", headers={"X-Forwarded-For": ip}).status_code  # noqa: E731
    assert [get("1.1.1.1"), get("1.1.1.1"), get("1.1.1.1")] == [307, 307, 429]
    assert get("2.2.2.2") == 307


def test_scans_stop_at_the_daily_cap(archive):
    make, _ = archive
    tc = make(daily_scan_cap=2)
    codes = [tc.get(f"/scan/1981-10-16/{p}", headers={"X-Forwarded-For": f"10.0.0.{p}"}).status_code
             for p in (1, 2, 3)]
    assert codes == [307, 307, 429]


def test_without_a_scan_bucket_scans_are_503(archive):
    make, _ = archive
    assert make(pages_bucket=None).get("/scan/1981-10-16/1").status_code == 503


def test_without_the_keyword_index_the_archive_is_503(tmp_path):
    settings = Settings(_env_file=None, openrouter_api_key="k", fts_path=tmp_path / "missing.sqlite",
                        pages_bucket="pages")
    tc = TestClient(create_app(settings, client_factory=lambda: None, s3_factory=FakeS3))
    assert tc.get("/today", params={"month": 1, "day": 1}).status_code == 503
    assert tc.get("/issue/1981-10-16").status_code == 503
    assert tc.get("/scan/1981-10-16/1").status_code == 503
    assert not (tmp_path / "missing.sqlite").exists()
