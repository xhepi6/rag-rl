"""Pipeline commands.

  uv run python -m pipeline.cli process --source D:/rilindja --years 1981
  uv run python -m pipeline.cli report
"""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

from pipeline.process import run
from pipeline.report import format_table, summarize
from pipeline.sources import find_sources
from pipeline.store import manifest_path, read_manifest

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data"
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("process", help="Extract and clean issues from zips/PDFs")
    p.add_argument("--source", required=True, help="Folder with RV-YYYY.zip files and/or RV-YYYYMMDD.pdf files")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output folder (default: <repo>/data)")
    p.add_argument("--years", type=int, nargs="+", help="Only these years")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--limit", type=int, help="Process at most N issues (for quick trials)")
    p.add_argument("--force", action="store_true", help="Reprocess issues already done")

    r = sub.add_parser("report", help="Summarize the manifest per year")
    r.add_argument("--out", default=str(DEFAULT_OUT))
    return parser


def cmd_process(args) -> int:
    source = Path(args.source)
    out = Path(args.out)
    if not source.is_dir():
        print(f"Source folder not found: {source}")
        return 1

    sources, warnings = find_sources(source, set(args.years) if args.years else None)
    for w in warnings:
        print(f"warning: {w}")
    if not sources:
        print("No PDFs matched.")
        return 0

    print(f"{len(sources)} issues found, workers={args.workers}, out={out}")
    started = time.perf_counter()

    def progress(i: int, total: int, r: dict) -> None:
        detail = r["error"] or f"{r['pages']}p {r['chunks']} chunks"
        print(f"[{i}/{total}] {r['issue_date']} {r['status']} {detail} {r['seconds']}s", flush=True)

    try:
        records = run(sources, out, workers=args.workers, force=args.force,
                      limit=args.limit, on_result=progress)
    except KeyboardInterrupt:
        print("\nInterrupted. Finished issues are saved; re-run the same command to resume.")
        return 130

    counts = Counter(r["status"] for r in records)
    elapsed = time.perf_counter() - started
    print(f"\nProcessed {len(records)} issues in {elapsed:.0f}s: "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if len(records) < len(sources) and not args.limit:
        print(f"Skipped {len(sources) - len(records)} already done (use --force to redo)")
    return 0


def cmd_report(args) -> int:
    manifest = read_manifest(manifest_path(Path(args.out)))
    if not manifest:
        print("No manifest yet. Run `process` first.")
        return 0
    print(format_table(summarize(manifest)))

    problems = [r for r in manifest.values() if r["status"] != "ok"]
    for status in ("error", "no_text_layer", "empty_file"):
        dates = sorted(r["issue_date"] for r in problems if r["status"] == status)
        if dates:
            shown = ", ".join(dates[:10]) + (f" … (+{len(dates) - 10})" if len(dates) > 10 else "")
            print(f"\n{status}: {shown}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Redirected output on Windows is cp1252: never crash on a character it lacks.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "process":
        return cmd_process(args)
    return cmd_report(args)


if __name__ == "__main__":
    raise SystemExit(main())
