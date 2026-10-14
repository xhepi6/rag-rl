import asyncio
import io

from PIL import Image

from app.retrieval import Hit
from app.scans import URL_EXPIRES, page_url, page_urls, source_images
from pipeline.pages import page_key
from tests.fakes import FakeS3

B = "rilindja-pages-test"


def _scan():
    buf = io.BytesIO()
    Image.new("L", (1200, 1800), 255).save(buf, "WEBP")
    return buf.getvalue()


def test_page_url_is_presigned_for_the_page_key():
    url = page_url(FakeS3(), B, "1981-04-01", 2)
    assert page_key("1981-04-01", 2) in url and f"X-Amz-Expires={URL_EXPIRES}" in url


def test_source_images_skip_missing_scans_and_hits_without_bbox():
    client = FakeS3()
    client.buckets[B] = {page_key("1981-04-01", 2): _scan()}
    hits = [Hit("a", "1981-04-01", 2, "t", 1.0, bbox=None),
            Hit("b", "1981-04-01", 3, "t", 1.0, bbox=[10, 10, 100, 100]),  # no scan
            Hit("c", "1981-04-01", 2, "t", 1.0, bbox=[10, 10, 100, 100]),
            Hit("d", "1981-04-01", 2, "t", 1.0, bbox=[200, 200, 300, 300])]
    images = asyncio.run(source_images(client, B, hits, max_crops=2))
    assert [im.rank for im in images] == [3]  # b missing, d beyond max_crops (2 with bbox)
    assert images[0].jpeg[:2] == b"\xff\xd8"


def test_source_images_rotate_the_bbox_of_sideways_scans():
    client = FakeS3()
    buf = io.BytesIO()
    Image.new("L", (1725, 1203), 255).save(buf, "WEBP")  # an 802x1150 pt page with /Rotate 270
    key = page_key("1981-04-24", 9)
    client.buckets[B] = {key: buf.getvalue()}
    client.metadata[key] = {"rotation": "270"}
    hits = [Hit("a", "1981-04-24", 9, "t", 1.0, bbox=[26, 989, 435, 1150])]
    [image] = asyncio.run(source_images(client, B, hits, max_crops=1))
    with Image.open(io.BytesIO(image.jpeg)) as im:
        assert im.width < im.height


def test_page_urls_only_for_scans_that_exist():
    client = FakeS3()
    client.buckets[B] = {page_key("1981-04-01", 2): _scan()}
    urls = asyncio.run(page_urls(client, B, [("1981-04-01", 2), ("1981-04-01", 3), ("1981-04-01", 2)]))
    assert list(urls) == [("1981-04-01", 2)]
    assert page_key("1981-04-01", 2) in urls[("1981-04-01", 2)]
    assert [n for n, _ in client.calls].count("head_object") == 2  # same page checked once


def test_scan_urls_expire_quickly():
    # A signed URL can be fetched any number of times until it expires (S3 egress).
    assert URL_EXPIRES <= 900
