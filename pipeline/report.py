"""Summarize the pipeline manifest per year."""

STATUSES = ("ok", "empty_file", "no_text_layer", "error")
COLUMNS = ("year", "issues", *STATUSES, "pages", "chunks", "seconds")


def _empty_row(year) -> dict:
    return {"year": year, "issues": 0, **{s: 0 for s in STATUSES},
            "pages": 0, "chunks": 0, "seconds": 0.0}


def summarize(manifest: dict[str, dict]) -> list[dict]:
    by_year: dict[int, dict] = {}
    total = _empty_row("total")
    for record in manifest.values():
        year = int(record["issue_date"][:4])
        year_row = by_year.setdefault(year, _empty_row(year))
        for row in (year_row, total):
            row["issues"] += 1
            row[record["status"]] += 1
            row["pages"] += record.get("pages", 0)
            row["chunks"] += record.get("chunks", 0)
            row["seconds"] = round(row["seconds"] + record.get("seconds", 0.0), 2)
    return [by_year[y] for y in sorted(by_year)] + [total]


def format_table(rows: list[dict]) -> str:
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in COLUMNS}
    lines = ["  ".join(c.rjust(widths[c]) for c in COLUMNS)]
    lines.append("  ".join("-" * widths[c] for c in COLUMNS))
    for row in rows:
        lines.append("  ".join(str(row[c]).rjust(widths[c]) for c in COLUMNS))
    return "\n".join(lines)
