"""Issue file naming: RV-YYYYMMDD.pdf."""

import re
from datetime import date

_PDF_NAME = re.compile(r"^RV-(\d{4})(\d{2})(\d{2})\.pdf$")


def parse_issue_date(filename: str) -> str | None:
    """Return the ISO issue date for a valid RV-YYYYMMDD.pdf name, else None."""
    m = _PDF_NAME.match(filename)
    if not m:
        return None
    year, month, day = (int(g) for g in m.groups())
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None
