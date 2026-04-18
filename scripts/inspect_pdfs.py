"""
Inspect all PDFs in data/raw/ and produce data/inspection-report.json.

For each PDF: page count, embedded text layer detection, text density,
image info (count, DPI, dimensions), and a routing decision
(direct_extraction vs ocr_needed).
"""

import json
import re
from pathlib import Path

import fitz  # PyMuPDF

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
REPORT_PATH = RAW_DIR.parent / "inspection-report.json"

# If average chars per page is above this, consider the text layer usable.
TEXT_DENSITY_THRESHOLD = 200


def parse_issue_date(filename: str) -> str | None:
    """Extract YYYY-MM-DD from RV-YYYYMMDD.pdf."""
    m = re.match(r"RV-(\d{4})(\d{2})(\d{2})\.pdf", filename)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def inspect_page(page: fitz.Page) -> dict:
    """Inspect a single page: text content, images."""
    text = page.get_text()
    char_count = len(text.strip())

    images = page.get_images(full=True)
    image_info = []
    for img in images:
        xref = img[0]
        try:
            img_meta = page.parent.extract_image(xref)
            image_info.append({
                "width": img_meta["width"],
                "height": img_meta["height"],
                "colorspace": img_meta.get("colorspace", 0),
                "bpc": img_meta.get("bpc", 0),
                "size_bytes": len(img_meta["image"]),
            })
        except Exception:
            image_info.append({"width": 0, "height": 0, "error": "extraction_failed"})

    # Estimate DPI from the largest image on the page.
    dpi = None
    if image_info:
        page_rect = page.rect
        largest = max(image_info, key=lambda i: i["width"] * i["height"])
        if page_rect.width > 0 and largest["width"] > 0:
            # page_rect is in points (72 per inch)
            dpi = round(largest["width"] / (page_rect.width / 72))

    return {
        "page_num": page.number + 1,
        "char_count": char_count,
        "image_count": len(images),
        "estimated_dpi": dpi,
        "images": image_info,
    }


def inspect_pdf(pdf_path: Path) -> dict:
    """Inspect a single PDF file."""
    doc = fitz.open(pdf_path)
    page_count = len(doc)

    pages = []
    total_chars = 0
    for page in doc:
        info = inspect_page(page)
        total_chars += info["char_count"]
        pages.append(info)
    doc.close()

    avg_chars_per_page = total_chars / page_count if page_count > 0 else 0
    has_text_layer = avg_chars_per_page > TEXT_DENSITY_THRESHOLD

    return {
        "filename": pdf_path.name,
        "issue_date": parse_issue_date(pdf_path.name),
        "page_count": page_count,
        "has_text_layer": has_text_layer,
        "avg_chars_per_page": round(avg_chars_per_page),
        "total_chars": total_chars,
        "routing": "direct_extraction" if has_text_layer else "ocr_needed",
        "pages": pages,
    }


def main():
    pdfs = sorted(RAW_DIR.glob("RV-*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {RAW_DIR}")
        return

    print(f"Inspecting {len(pdfs)} PDFs in {RAW_DIR}\n")

    report = []
    for pdf_path in pdfs:
        print(f"  {pdf_path.name} ...", end=" ", flush=True)
        result = inspect_pdf(pdf_path)
        report.append(result)
        print(
            f"{result['page_count']} pages, "
            f"{'has text' if result['has_text_layer'] else 'no text'} "
            f"({result['avg_chars_per_page']} chars/page avg), "
            f"→ {result['routing']}"
        )

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReport written to {REPORT_PATH}")

    # Summary table
    print("\n  ISSUE DATE    PAGES  TEXT?  AVG CHARS  DPI     ROUTING")
    print("  " + "-" * 65)
    for r in report:
        dpi_vals = [p["estimated_dpi"] for p in r["pages"] if p["estimated_dpi"]]
        dpi_str = str(dpi_vals[0]) if dpi_vals else "?"
        print(
            f"  {r['issue_date']}  "
            f"{r['page_count']:>5}  "
            f"{'yes' if r['has_text_layer'] else ' no':>5}  "
            f"{r['avg_chars_per_page']:>9}  "
            f"{dpi_str:>5}  "
            f"{r['routing']}"
        )


if __name__ == "__main__":
    main()
