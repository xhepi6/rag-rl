"""Pipeline output: gzip JSON per issue and an append-only manifest. Always UTF-8."""

import gzip
import json
import os
from pathlib import Path


def issue_path(out_dir: Path, issue_date: str) -> Path:
    return out_dir / "processed" / issue_date[:4] / f"{issue_date}.json.gz"


def manifest_path(out_dir: Path) -> Path:
    return out_dir / "manifest.jsonl"


def write_issue(path: Path, chunks: list[dict]) -> None:
    """Write atomically: a crash mid-write never leaves a file at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # errors="replace": broken PDF text layers can contain lone surrogates.
    with gzip.open(tmp, "wt", encoding="utf-8", errors="replace") as f:
        json.dump(chunks, f, ensure_ascii=False)
    os.replace(tmp, path)


def read_issue(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def append_manifest(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", errors="replace") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_manifest(path: Path) -> dict[str, dict]:
    """Last record per issue_date. Ignores a truncated final line from a crash."""
    if not path.exists():
        return {}
    records: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[record["issue_date"]] = record
    return records
