"""Find issue PDFs in a folder of yearly zips and/or loose PDFs."""

import zipfile
from dataclasses import dataclass
from pathlib import Path

from pipeline.naming import parse_issue_date


@dataclass(frozen=True)
class PdfSource:
    issue_date: str
    name: str
    container: Path
    member: str | None  # None for a loose PDF file
    size: int

    @property
    def year(self) -> int:
        return int(self.issue_date[:4])

    @property
    def label(self) -> str:
        if self.member is None:
            return self.name
        return f"{self.container.name}:{self.member}"


def _zip_sources(zip_path: Path, warnings: list[str]) -> list[PdfSource]:
    found = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            name = info.filename.rsplit("/", 1)[-1]
            issue_date = parse_issue_date(name)
            if issue_date is None:
                warnings.append(f"skipped {zip_path.name}:{info.filename} (not RV-YYYYMMDD.pdf)")
                continue
            found.append(PdfSource(issue_date, name, zip_path, info.filename, info.file_size))
    return found


def find_sources(
    root: Path, years: set[int] | None = None
) -> tuple[list[PdfSource], list[str]]:
    """Scan root (non-recursive): *.zip first, then loose *.pdf files."""
    warnings: list[str] = []
    candidates: list[PdfSource] = []

    for zip_path in sorted(root.glob("*.zip")):
        try:
            candidates.extend(_zip_sources(zip_path, warnings))
        except zipfile.BadZipFile as e:
            warnings.append(f"skipped {zip_path.name} (bad zip: {e})")

    for pdf_path in sorted(root.glob("*.pdf")):
        issue_date = parse_issue_date(pdf_path.name)
        if issue_date is None:
            warnings.append(f"skipped {pdf_path.name} (not RV-YYYYMMDD.pdf)")
            continue
        candidates.append(
            PdfSource(issue_date, pdf_path.name, pdf_path, None, pdf_path.stat().st_size)
        )

    by_date: dict[str, PdfSource] = {}
    for src in candidates:
        if src.issue_date in by_date:
            warnings.append(
                f"duplicate {src.issue_date}: kept {by_date[src.issue_date].label}, skipped {src.label}"
            )
            continue
        by_date[src.issue_date] = src

    sources = [
        s for s in sorted(by_date.values(), key=lambda s: s.issue_date)
        if years is None or s.year in years
    ]
    return sources, warnings


def read_bytes(src: PdfSource) -> bytes:
    """Read one PDF's bytes from its zip or from disk."""
    if src.member is None:
        return src.container.read_bytes()
    with zipfile.ZipFile(src.container) as zf:
        return zf.read(src.member)
