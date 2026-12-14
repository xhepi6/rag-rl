import zipfile
from pathlib import Path

import fitz
import pytest

from pipeline.settings import PipelineSettings


@pytest.fixture(autouse=True)
def _ignore_local_env_file(monkeypatch):
    """Tests see the code defaults, not the developer's .env (CI has none)."""
    monkeypatch.setitem(PipelineSettings.model_config, "env_file", None)

# Short lines (~180 pt wide at 9 pt) so a left-column block never reaches
# the right column at x=320. insert_text does not wrap; "\n" starts a new line.
LOREM = (
    "Kuvendi i Krahines mbajti\n"
    "mbledhjen e rregullt ku u\n"
    "diskutua per planin e\n"
    "zhvillimit ekonomik dhe per\n"
    "detyrat e organizatave te\n"
    "punes se bashkuar sot."
)


def make_pdf(pages: list[list[tuple[float, float, str]]]) -> bytes:
    """Build a PDF. Each page is a list of (x, y, text[, fontsize]) blocks on an A4 page."""
    doc = fitz.open()
    for blocks in pages:
        page = doc.new_page(width=595, height=842)
        for x, y, text, *size in blocks:
            page.insert_text((x, y), text, fontsize=size[0] if size else 9)
    data = doc.tobytes()
    doc.close()
    return data


def two_column_page() -> list[tuple[float, float, str]]:
    """Two columns, two blocks each, far apart so they never merge."""
    return [
        (320, 100, "RIGHT-TOP " + LOREM),
        (50, 400, "LEFT-BOTTOM " + LOREM),
        (50, 100, "LEFT-TOP " + LOREM),
        (320, 400, "RIGHT-BOTTOM " + LOREM),
    ]


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    """Write an uncompressed zip like the source archive's yearly zips."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _blocked(*args, **kwargs):
    raise RuntimeError("real AWS client blocked in tests: pass a FakeS3Vectors client")


def _no_http(*args, **kwargs):
    raise RuntimeError("real HTTP blocked in tests: pass an httpx.MockTransport")


@pytest.fixture(autouse=True)
def block_real_http(monkeypatch):
    """No test may reach OpenRouter (a real key in .env means a real bill)."""
    import httpx

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _no_http)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _no_http)


@pytest.fixture(autouse=True)
def block_real_aws(monkeypatch):
    """No test may ever build a real boto3 client (real credentials, real bill)."""
    import pipeline.cli
    import pipeline.vectors

    monkeypatch.setattr(pipeline.vectors, "make_client", _blocked)
    monkeypatch.setattr(pipeline.vectors, "make_s3_client", _blocked)
    monkeypatch.setattr(pipeline.cli, "_default_client", _blocked)
    monkeypatch.setattr(pipeline.cli, "_default_s3_client", _blocked)
