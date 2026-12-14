"""Pipeline commands.

  uv run python -m pipeline.cli process --source /path/to/rilindja --years 1981
  uv run python -m pipeline.cli report
  uv run python -m pipeline.cli embed --years 1981
  uv run python -m pipeline.cli fts --years 1981
  uv run python -m pipeline.cli upload --years 1981        # dry run; --yes to upload
  uv run python -m pipeline.cli search "Tito" --backend fts
  uv run python -m pipeline.cli eval --golden eval/golden-1981.json   # local, free
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from pipeline.compat import PASS_THRESHOLD, compare, sample_texts
from pipeline.embed import embed_issues, processed_issue_dates
from pipeline.fts import build as build_fts, fts_path, search as fts_search
from pipeline.process import process_source, process_source_v2, run
from pipeline.report import format_table, summarize
from pipeline.settings import get_settings
from pipeline.sources import find_sources
from pipeline.store import manifest_path, read_manifest
from pipeline.upload import UploadStopped, plan_upload, total, upload
from pipeline.vectors import create_index, index_exists, make_client, query, year_filter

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
    p.add_argument("--chunking", choices=["v1", "v2"], default="v1",
                   help="v1: one chunk per block; v2: article chunks with headlines (use a separate --out)")

    r = sub.add_parser("report", help="Summarize the manifest per year")
    r.add_argument("--out", default=str(DEFAULT_OUT))

    e = sub.add_parser("embed", help="Embed processed issues with bge-m3 on the local GPU")
    e.add_argument("--out", default=str(DEFAULT_OUT))
    e.add_argument("--years", type=int, nargs="+")
    e.add_argument("--force", action="store_true")
    e.add_argument("--batch-size", type=int, default=16)

    c = sub.add_parser("compat", help="Compare local and OpenRouter bge-m3 vectors")
    c.add_argument("--out", default=str(DEFAULT_OUT))
    c.add_argument("--n", type=int, default=20)

    f = sub.add_parser("fts", help="Build the SQLite FTS5 keyword index")
    f.add_argument("--out", default=str(DEFAULT_OUT))
    f.add_argument("--years", type=int, nargs="+")

    u = sub.add_parser("upload", help="Upload embeddings to S3 Vectors (dry run unless --yes)")
    u.add_argument("--out", default=str(DEFAULT_OUT))
    u.add_argument("--years", type=int, nargs="+")
    u.add_argument("--model", default="bge-m3", help=argparse.SUPPRESS)
    u.add_argument("--yes", action="store_true", help="Actually upload (costs money)")
    u.add_argument("--create-index", action="store_true", help="Create bucket/index if missing")
    u.add_argument("--max-vectors", type=int, default=500_000)
    u.add_argument("--max-cost-usd", type=float, default=1.00, help="Cap on the upload (PUT) cost")
    u.add_argument("--force", action="store_true", help="Re-upload even if unchanged")
    u.add_argument("--workers", type=int, default=4, help="Issues uploaded in parallel")

    v = sub.add_parser("eval", help="Score retrieval on a golden set (local GPU, free)")
    v.add_argument("--out", default=str(DEFAULT_OUT))
    v.add_argument("--golden", required=True)
    v.add_argument("--modes", nargs="+", default=["dense", "keyword", "hybrid"],
                   choices=["dense", "keyword", "hybrid"])
    v.add_argument("--k", type=int, default=10)
    v.add_argument("--label", help="Results file name (default: the --out folder name)")
    v.add_argument("--results-dir", default=str(DEFAULT_OUT.parent / "eval" / "results"))

    a = sub.add_parser("eval-answers", help="Score LLM answers on a golden set (OpenRouter, a few cents)")
    a.add_argument("--out", default=str(DEFAULT_OUT))
    a.add_argument("--golden", required=True)
    a.add_argument("--variants", nargs="+", default=["chunks", "page"], choices=["chunks", "page", "crops"])
    a.add_argument("--limit", type=int, default=5, help="Sources per question (the app default)")
    a.add_argument("--source", help="USB folder with the zips (needed for the crops variant)")
    a.add_argument("--crops", type=int, default=3, help="Scans per question in the crops variant")
    a.add_argument("--page-context-pages", type=int, default=3,
                   help="Pages of context in the page and crops variants (independent of the app default)")
    a.add_argument("--label", required=True)
    a.add_argument("--results-dir", default=str(DEFAULT_OUT.parent / "eval" / "results"))
    a.add_argument("--yes", action="store_true", help="Call the LLM (costs money)")
    a.add_argument("--max-cost-usd", type=float, default=1.00)

    ps = sub.add_parser("pages-sample", help="Render a few issues per year and estimate scan storage (free)")
    ps.add_argument("--source", required=True)
    ps.add_argument("--out", default=str(DEFAULT_OUT))
    ps.add_argument("--per-year", type=int, default=2)
    ps.add_argument("--save", help="Write the sample images here for a visual check")

    pu = sub.add_parser("pages-upload", help="Render page scans and upload them to S3 (dry run unless --yes)")
    pu.add_argument("--source", required=True)
    pu.add_argument("--out", default=str(DEFAULT_OUT))
    pu.add_argument("--years", type=int, nargs="+")
    pu.add_argument("--yes", action="store_true", help="Actually upload (costs money)")
    pu.add_argument("--create-bucket", action="store_true", help="Create the private bucket if missing")
    pu.add_argument("--workers", type=int, default=4)
    pu.add_argument("--kb-per-page", type=float, default=230.0, help="From pages-sample, for the estimate")
    pu.add_argument("--max-cost-usd", type=float, default=1.00, help="Cap on the PUT cost")
    pu.add_argument("--max-gb", type=float, default=40.0, help="Stop when this much is stored")

    s = sub.add_parser("search", help="Search the keyword index or S3 Vectors")
    s.add_argument("query")
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--backend", choices=["fts", "vectors"], default="fts")
    s.add_argument("--embedder", choices=["local", "openrouter"], default="local")
    s.add_argument("--year-from", type=int)
    s.add_argument("--year-to", type=int)
    s.add_argument("--limit", type=int, default=10)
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
                      limit=args.limit, on_result=progress,
                      process=process_source_v2 if args.chunking == "v2" else process_source)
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


def _default_client():
    return make_client(get_settings().aws_region, bulk=True)


def _default_embedder(kind: str):
    from pipeline.embed import LocalBgeM3, OpenRouterBgeM3

    if kind == "openrouter":
        settings = get_settings()
        if not settings.openrouter_api_key:
            raise SystemExit("OPENROUTER_API_KEY is not set (env or .env)")
        return OpenRouterBgeM3(settings.openrouter_api_key, settings.openrouter_base_url)
    return LocalBgeM3()


def _years(args):
    return set(args.years) if getattr(args, "years", None) else None


def cmd_embed(args, embedder_factory) -> int:
    out = Path(args.out)
    dates = processed_issue_dates(out, _years(args))
    if not dates:
        print("No processed issues matched. Run `process` first.")
        return 0
    embedder = embedder_factory("local")
    if hasattr(embedder, "batch_size"):
        embedder.batch_size = args.batch_size
    started = time.perf_counter()
    chunks_done = 0

    def progress(i, total_, date, n, secs):
        nonlocal chunks_done
        chunks_done += n
        rate = chunks_done / max(time.perf_counter() - started, 1e-9)
        print(f"[{i}/{total_}] {date} {n} chunks {secs}s ({rate:.0f} chunks/s)", flush=True)

    done = embed_issues(dates, out, embedder, force=args.force, on_result=progress)
    print(f"\nEmbedded {done} issues ({chunks_done:,} chunks) in {time.perf_counter() - started:.0f}s; "
          f"{len(dates) - done} already up to date")
    return 0


def cmd_compat(args, embedder_factory) -> int:
    settings = get_settings()
    if not settings.openrouter_api_key:
        print("OPENROUTER_API_KEY is not set. Add it to .env, then re-run `compat`.")
        return 2
    texts = sample_texts(Path(args.out), n=args.n)
    if not texts:
        print("No processed chunks to sample. Run `process` first.")
        return 1
    result = compare(embedder_factory("local"), embedder_factory("openrouter"), texts)
    verdict = "PASS" if result["min"] >= PASS_THRESHOLD else "FAIL"
    print(f"{verdict}: {result['n']} texts, cosine min={result['min']:.4f} "
          f"mean={result['mean']:.4f} (threshold {PASS_THRESHOLD})")
    return 0 if verdict == "PASS" else 1


def cmd_fts(args) -> int:
    out = Path(args.out)
    dates = processed_issue_dates(out, _years(args))
    started = time.perf_counter()
    rows = build_fts(out, dates)
    size_mb = fts_path(out).stat().st_size / 1e6
    print(f"Indexed {rows:,} chunks from {len(dates)} issues in {time.perf_counter() - started:.0f}s "
          f"({size_mb:.0f} MB at {fts_path(out)})")
    return 0


def cmd_upload(args, client_factory) -> int:
    out = Path(args.out)
    settings = get_settings()
    bucket, index = settings.vector_bucket, settings.vector_index
    dates = processed_issue_dates(out, _years(args))
    plans, warnings = plan_upload(dates, out, args.model, bucket, index, force=args.force)
    for w in warnings[:20]:
        print(f"warning: {w}")
    if len(warnings) > 20:
        print(f"warning: … and {len(warnings) - 20} more")
    estimate = total(plans)
    print(f"Target: s3vectors://{bucket}/{index} ({settings.aws_region})")
    print(f"To upload: {len(plans)} issues, {estimate.format()}")
    if not plans:
        print("Nothing to upload.")
        return 0
    if not args.yes:
        print("DRY RUN: nothing was sent to AWS. Add --yes to upload.")
        return 0
    if estimate.vectors > args.max_vectors:
        print(f"Refusing: {estimate.vectors:,} vectors exceeds the cap --max-vectors {args.max_vectors:,}")
        return 1
    if estimate.put_usd > args.max_cost_usd:
        print(f"Refusing: upload ~ ${estimate.put_usd:.2f} exceeds the cap --max-cost-usd {args.max_cost_usd:.2f}")
        return 1

    try:
        client = client_factory()
        if not index_exists(client, bucket, index):
            if not args.create_index:
                print(f"Index {bucket}/{index} does not exist. Re-run with --create-index to create it.")
                return 1
            create_index(client, bucket, index)
            print(f"Created {bucket}/{index}")
    except (ClientError, BotoCoreError) as e:
        print(f"AWS error before uploading anything: {type(e).__name__}: {e}")
        return 1

    def progress(i, total_, date, n):
        print(f"[{i}/{total_}] {date} {n} vectors", flush=True)

    try:
        sent = upload(plans, out, args.model, client, bucket, index, on_result=progress,
                      workers=args.workers)
    except UploadStopped as stop:
        if isinstance(stop.cause, KeyboardInterrupt):
            print(f"\nInterrupted at {stop.issue_date}. {stop.done}/{stop.total} issues uploaded; "
                  "re-run the same command to resume.")
            return 130
        print(f"\nStopped at {stop.issue_date} ({type(stop.cause).__name__}: {stop.cause}). "
              f"{stop.done}/{stop.total} issues uploaded; re-run the same command to resume.")
        return 1
    print(f"\nUploaded {sent:,} vectors.")
    return 0


def cmd_search(args, client_factory, embedder_factory) -> int:
    out = Path(args.out)
    if args.backend == "fts":
        hits = fts_search(fts_path(out), args.query, args.year_from, args.year_to, args.limit)
        rows = [(h["issue_date"], h["page"], h["score"], h["text"]) for h in hits]
    else:
        settings = get_settings()
        vector = embedder_factory(args.embedder).encode([args.query])[0].tolist()
        hits = query(client_factory(), settings.vector_bucket, settings.vector_index, vector,
                     args.limit, year_filter(args.year_from, args.year_to))
        rows = [(h["metadata"].get("issue_date"), h["metadata"].get("page"), h["distance"],
                 h["metadata"].get("text", "")) for h in hits]
    if not rows:
        print("No results.")
    for i, (date, page, score, text) in enumerate(rows, 1):
        snippet = text.replace("\n", " ")[:160]
        print(f"{i}. [{date} p.{page}] {score:.4f}  {snippet}")
    return 0


def cmd_eval(args, embedder_factory) -> int:
    from pipeline.evaluate import LocalIndex, load_golden, run_modes

    out = Path(args.out)
    golden = load_golden(Path(args.golden))
    years = {int(a["issue_date"][:4]) for item in golden for a in item["answers"]}
    dates = processed_issue_dates(out, years)
    embedder = embedder_factory("local")
    index = LocalIndex(out, embedder.name, dates)
    results = run_modes(golden, index, embedder, args.modes, k=args.k)
    print(f"{len(golden)} questions, {len(index.meta):,} chunks (avg {index.avg_chars:.0f} chars) "
          f"from {len(dates)} issues in {out}")
    print(f"{'mode':<8} {'hit@1':>6} {'hit@5':>6} {'hit@10':>7} {'mrr':>6}")
    for mode, m in results.items():
        print(f"{mode:<8} {m['hit@1']:>6.2f} {m['hit@5']:>6.2f} {m['hit@10']:>7.2f} {m['mrr']:>6.3f}")
        for t, pm in m["per_type"].items():
            print(f"  {t:<12} n={pm['n']:<3} hit@5={pm['hit@5']:.2f} mrr={pm['mrr']:.3f}")
    label = args.label or out.name
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{label}.json"
    path.write_text(json.dumps({"label": label, "out": str(out), "golden": str(args.golden),
                                "chunks": len(index.meta), "avg_chars": index.avg_chars,
                                "modes": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path}")
    return 0


def cmd_eval_answers(args, embedder_factory, llm_transport=None) -> int:
    from app.config import Settings
    from pipeline.answer_eval import estimate_usd, make_ask, run_variant, score_answers
    from pipeline.evaluate import LocalIndex, hybrid_search, load_golden

    out = Path(args.out)
    golden = load_golden(Path(args.golden))
    settings = Settings(page_context_pages=args.page_context_pages)
    est = estimate_usd(len(golden), args.variants, settings.llm_max_tokens)
    print(f"{len(golden)} questions x {len(args.variants)} variants with {settings.llm_model}: "
          f"up to ~${est:.2f}")
    if est > args.max_cost_usd:
        print(f"Refusing: above the cap --max-cost-usd {args.max_cost_usd:.2f}")
        return 1
    if not args.yes:
        print("DRY RUN: no LLM call made. Add --yes to run.")
        return 0
    if not settings.openrouter_api_key:
        print("OPENROUTER_API_KEY missing in .env")
        return 2
    if "crops" in args.variants and not args.source:
        print("The crops variant needs --source (the USB folder with the zips)")
        return 2
    years = {int(a["issue_date"][:4]) for item in golden for a in item["answers"]}
    embedder = embedder_factory("local")
    index = LocalIndex(out, embedder.name, processed_issue_dates(out, years))
    search = hybrid_search(index, embedder, args.limit)
    images_for = None
    if "crops" in args.variants:
        from pipeline.answer_eval import local_crops
        images_for = local_crops(Path(args.source), args.crops)
    results = {}
    for variant in args.variants:
        ask = make_ask(settings, fts_path(out), variant, images_for, llm_transport)
        answers, errors = run_variant(golden, search, ask)
        scored = score_answers(golden, answers)
        results[variant] = {**scored, "errors": errors, "answers": answers}
        print(f"{variant:<7} cites_correct_page={scored['cites_correct_page']:.2f} "
              f"no_answer={scored['no_answer']:.2f} avg_citations={scored['avg_citations']:.1f} "
              f"errors={errors}")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{args.label}.json"
    path.write_text(json.dumps({"label": args.label, "model": settings.llm_model,
                                "page_context_pages": settings.page_context_pages,
                                "page_context_chars": settings.page_context_chars,
                                "variants": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path}")
    return 0


def cmd_pages_sample(args) -> int:
    from pipeline.costs import PageEstimate
    from pipeline.pages import render_issue, sample_issues
    from pipeline.sources import read_bytes

    out = Path(args.out)
    manifest = read_manifest(manifest_path(out))
    picked = sample_issues(manifest, args.per_year)
    sources = {s.issue_date: s for s in find_sources(Path(args.source), {int(d[:4]) for d in picked})[0]}
    sizes: dict[str, tuple[int, int]] = {}
    for date in picked:
        if date not in sources:
            continue
        pages = render_issue(read_bytes(sources[date]))
        if args.save:
            folder = Path(args.save)
            folder.mkdir(parents=True, exist_ok=True)
            for i, body in enumerate(pages, 1):
                (folder / f"{date}-p{i:03d}.webp").write_bytes(body)
        n, b = sizes.get(date[:4], (0, 0))
        sizes[date[:4]] = (n + len(pages), b + sum(len(p) for p in pages))
    if not sizes:
        print("No sample issue found in --source")
        return 1
    for year, (n, b) in sorted(sizes.items()):
        print(f"{year}: {n} pages sampled, {b / n / 1024:.0f} KB/page")
    overall = sum(b for _, b in sizes.values()) / sum(n for n, _ in sizes.values())
    ok = [(d, r) for d, r in manifest.items() if r.get("status") == "ok"]
    total_pages = sum(r.get("pages", 0) for _, r in ok)
    est_bytes = sum(r.get("pages", 0) * (sizes[d[:4]][1] / sizes[d[:4]][0] if d[:4] in sizes else overall)
                    for d, r in ok)
    print("Estimate: " + PageEstimate(total_pages, int(est_bytes)).format())
    return 0


def _default_s3_client():
    from pipeline import vectors

    return vectors.make_s3_client(get_settings().aws_region, bulk=True)


def cmd_pages_upload(args, s3_client_factory) -> int:
    from pipeline.costs import PageEstimate
    from pipeline.page_upload import BucketMissing, PagesStopped, ensure_bucket, is_uploaded, upload_pages

    settings = get_settings()
    bucket = settings.pages_bucket
    if not bucket:
        print("PAGES_BUCKET is not set in .env")
        return 2
    out = Path(args.out)
    manifest = read_manifest(manifest_path(out))
    years = set(args.years) if args.years else None
    ok = sorted(d for d, r in manifest.items() if r.get("status") == "ok"
                and (years is None or int(d[:4]) in years))
    sources = {s.issue_date: s for s in find_sources(Path(args.source), years)[0]}
    todo = [sources[d] for d in ok if d in sources and not is_uploaded(out, bucket, d)]
    pages = sum(manifest[s.issue_date].get("pages", 0) for s in todo)
    est = PageEstimate(pages, int(pages * args.kb_per_page * 1024))
    print(f"Target: s3://{bucket}/pages/ ({settings.aws_region})")
    if not todo:
        print("Nothing to upload.")
        return 0
    print(f"To upload: {len(todo)} issues, {est.format()}")
    if est.upload_usd > args.max_cost_usd:
        print(f"Refusing: upload ~ ${est.upload_usd:.2f} is above the cap --max-cost-usd {args.max_cost_usd:.2f}")
        return 1
    if est.bytes > args.max_gb * 1e9:
        print(f"Refusing: ~{est.bytes / 1e9:.1f} GB is above the cap --max-gb {args.max_gb}")
        return 1
    if not args.yes:
        print("DRY RUN: nothing was sent to AWS. Add --yes to upload.")
        return 0
    client = s3_client_factory()
    try:
        ensure_bucket(client, bucket, settings.aws_region, args.create_bucket)
    except BucketMissing:
        print(f"Bucket {bucket} does not exist. Add --create-bucket to create it (private).")
        return 1
    try:
        issues, sent = upload_pages(client, bucket, out, todo, workers=args.workers,
                                    max_bytes=int(args.max_gb * 1e9),
                                    on_result=lambda i, n, d: print(f"[{i}/{n}] {d}", flush=True))
    except PagesStopped as e:
        print(f"Stopped at {e.issue_date} ({type(e.cause).__name__}: {e.cause}). "
              f"{e.done}/{e.total} issues uploaded; re-run the same command to resume.")
        return 130 if isinstance(e.cause, KeyboardInterrupt) else 1
    print(f"Uploaded {issues} issues, {sent / 1e9:.2f} GB.")
    return 0


def main(argv: list[str] | None = None, *, client_factory=None, embedder_factory=None,
         llm_transport=None, s3_client_factory=None) -> int:
    # Redirected output on Windows is cp1252: never crash on a character it lacks.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    client_factory = client_factory or _default_client
    embedder_factory = embedder_factory or _default_embedder
    if args.command == "process":
        return cmd_process(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "embed":
        return cmd_embed(args, embedder_factory)
    if args.command == "compat":
        return cmd_compat(args, embedder_factory)
    if args.command == "fts":
        return cmd_fts(args)
    if args.command == "upload":
        return cmd_upload(args, client_factory)
    if args.command == "eval":
        return cmd_eval(args, embedder_factory)
    if args.command == "eval-answers":
        return cmd_eval_answers(args, embedder_factory, llm_transport)
    if args.command == "pages-sample":
        return cmd_pages_sample(args)
    if args.command == "pages-upload":
        return cmd_pages_upload(args, s3_client_factory or _default_s3_client)
    return cmd_search(args, client_factory, embedder_factory)

if __name__ == "__main__":
    raise SystemExit(main())
