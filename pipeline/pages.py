"""Page scans: rendered once on the PC, stored in S3, cropped per article for the LLM.

PyMuPDF is imported lazily: the server has Pillow (for crop) but not PyMuPDF."""

import io

from PIL import Image

ZOOM = 1.5          # an 811 pt page -> ~1217 px; body text stays legible (phase-4b doc)
WEBP_QUALITY = 50   # ~230 KB per grayscale page
CONTENT_TYPE = "image/webp"
CROP_PAD_PT = 6
MAX_CROP_SIDE = 1536
CROP_JPEG_QUALITY = 80


def page_key(issue_date: str, page: int) -> str:
    return f"pages/{issue_date[:4]}/{issue_date}/p{page:03d}.webp"


def render_issue(data: bytes, zoom: float = ZOOM, quality: int = WEBP_QUALITY) -> list[bytes]:
    """Every page of one issue PDF as grayscale WebP, page 1 first."""
    import fitz

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        pages = []
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples, "raw", "L", pix.stride)
            buf = io.BytesIO()
            img.save(buf, "WEBP", quality=quality)
            pages.append(buf.getvalue())
        return pages
    finally:
        doc.close()


def page_rotations(data: bytes) -> list[int]:
    """/Rotate of every page (0, 90, 180, 270), page 1 first."""
    import fitz

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return [page.rotation for page in doc]
    finally:
        doc.close()


def _rotate_bbox(bbox_pt, rotation: int, width_pt: float, height_pt: float) -> tuple:
    """Unrotated page points (text extraction) -> points on the upright render.
    width_pt/height_pt are the upright page size; same mapping as PyMuPDF's rotation_matrix."""
    x0, y0, x1, y1 = bbox_pt
    if rotation == 90:
        return (width_pt - y1, x0, width_pt - y0, x1)
    if rotation == 180:
        return (width_pt - x1, height_pt - y1, width_pt - x0, height_pt - y0)
    if rotation == 270:
        return (y0, height_pt - x1, y1, height_pt - x0)
    return (x0, y0, x1, y1)


def crop(image: bytes, bbox_pt, zoom: float = ZOOM, rotation: int = 0) -> bytes:
    """The article region (bbox in PDF points) of a page image as JPEG, padded, size-capped.
    rotation is the page's /Rotate: the render is upright, the bbox is not."""
    with Image.open(io.BytesIO(image)) as im:
        im = im.convert("L")
        x0, y0, x1, y1 = _rotate_bbox(bbox_pt, rotation, im.width / zoom, im.height / zoom)
        box = (max(0, int((x0 - CROP_PAD_PT) * zoom)), max(0, int((y0 - CROP_PAD_PT) * zoom)),
               min(im.width, int((x1 + CROP_PAD_PT) * zoom) + 1),
               min(im.height, int((y1 + CROP_PAD_PT) * zoom) + 1))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"bbox {bbox_pt} is outside the {im.width}x{im.height} image")
        part = im.crop(box)
        part.thumbnail((MAX_CROP_SIDE, MAX_CROP_SIDE))
        buf = io.BytesIO()
        part.save(buf, "JPEG", quality=CROP_JPEG_QUALITY)
        return buf.getvalue()


def sample_issues(manifest: dict[str, dict], per_year: int) -> list[str]:
    """First, middle and last ok issue of each year (deterministic, spread over the year)."""
    by_year: dict[str, list[str]] = {}
    for date in sorted(manifest):
        if manifest[date].get("status") == "ok":
            by_year.setdefault(date[:4], []).append(date)
    picked: list[str] = []
    for dates in by_year.values():
        if len(dates) <= per_year:
            picked += dates
            continue
        step = (len(dates) - 1) / (per_year - 1) if per_year > 1 else 0
        picked += sorted({dates[round(i * step)] for i in range(per_year)})
    return picked
