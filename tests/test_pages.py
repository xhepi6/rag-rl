import io

import fitz
import pytest
from PIL import Image, ImageChops

from pipeline.costs import PageEstimate
from pipeline.pages import MAX_CROP_SIDE, crop, page_key, page_rotations, render_issue, sample_issues
from tests.conftest import make_pdf, two_column_page


def test_page_key():
    assert page_key("1981-04-01", 2) == "pages/1981/1981-04-01/p002.webp"


def test_render_issue_gives_grayscale_webp_per_page():
    data = make_pdf([two_column_page(), two_column_page()])
    pages = render_issue(data)
    assert len(pages) == 2
    width = fitz.open(stream=data, filetype="pdf")[0].rect.width
    with Image.open(io.BytesIO(pages[0])) as im:
        assert im.format == "WEBP"
        assert abs(im.width - width * 1.5) <= 1
        # WebP has no grayscale mode (Pillow decodes it as RGB): check the pixels are gray.
        r, g, b = im.convert("RGB").split()
        assert ImageChops.difference(r, g).getextrema()[1] <= 2
        assert ImageChops.difference(r, b).getextrema()[1] <= 2


def _webp(w, h):
    buf = io.BytesIO()
    Image.new("L", (w, h), 255).save(buf, "WEBP")
    return buf.getvalue()


def test_crop_maps_points_to_pixels_with_padding():
    out = crop(_webp(300, 450), [10, 10, 50, 50], zoom=1.5)
    with Image.open(io.BytesIO(out)) as im:
        assert im.format == "JPEG"
        # x: int((10-6)*1.5)=6 .. int((50+6)*1.5)+1=85
        assert im.size == (79, 79)


def test_crop_caps_the_longest_side():
    out = crop(_webp(3000, 3000), [0, 0, 2000, 2000], zoom=1.0)
    with Image.open(io.BytesIO(out)) as im:
        assert max(im.size) == MAX_CROP_SIDE


def test_crop_outside_the_image_raises():
    with pytest.raises(ValueError):
        crop(_webp(100, 100), [500, 500, 600, 600], zoom=1.0)


def test_sample_issues_first_middle_last_ok_issue_per_year():
    manifest = {f"1981-01-{d:02d}": {"status": "ok"} for d in range(1, 10)}
    manifest["1981-01-05"] = {"status": "empty_file"}
    manifest["1982-01-01"] = {"status": "ok"}
    assert sample_issues(manifest, 3) == ["1981-01-01", "1981-01-06", "1981-01-09", "1982-01-01"]


def test_page_estimate():
    e = PageEstimate(pages=139_529, bytes=32_000_000_000)
    assert round(e.upload_usd, 2) == 0.70
    assert round(e.storage_usd_month, 2) == 0.74
    assert "139,529 pages" in e.format()


def test_pages_sample_command(tmp_path, capsys):
    from pipeline.cli import main
    from pipeline.store import append_manifest, manifest_path
    from tests.conftest import make_zip

    src = tmp_path / "archive"
    src.mkdir()
    make_zip(src / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    out = tmp_path / "out"
    append_manifest(manifest_path(out), {"issue_date": "1981-04-01", "status": "ok", "pages": 1})
    assert main(["pages-sample", "--source", str(src), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "1981" in text and "KB/page" in text and "1 pages" in text


def test_crop_follows_page_rotation():
    # Some scans are stored sideways with /Rotate: text bboxes are unrotated, the render is upright.
    doc = fitz.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((50, 100), "Rilindja", fontsize=40)
    page.set_rotation(270)
    bbox = page.get_text("blocks")[0][:4]
    data = doc.tobytes()
    [scan] = render_issue(data)
    assert page_rotations(data) == [270]
    with Image.open(io.BytesIO(crop(scan, bbox, rotation=270))) as im:
        assert im.height > im.width  # the line of text now runs vertically
        assert im.convert("L").getextrema()[0] < 100  # and it is inside the crop
