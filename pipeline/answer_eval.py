"""Answer-level evaluation: does the LLM cite a page the golden set says holds the answer?

Retrieval is local and free (LocalIndex); answers come from the real OpenRouter LLM, so a
run costs a few cents. Variants: chunks only, + page context, + page context and scans."""

import asyncio
import re
from collections.abc import Callable
from pathlib import Path

from app.context import page_contexts
from app.errors import ServiceError
from app.generation import generate
from app.retrieval import Hit

VARIANTS = ("chunks", "page", "crops")
CITATION = re.compile(r"(\d{4}-\d{2}-\d{2})\s*,\s*(?:p|f|faqe|faqja|page)\.?\s*(\d+)", re.IGNORECASE)
NO_ANSWER = ("nuk ka informacion", "nuk përmbajnë", "nuk u gjetën", "nuk jepet")
# google/gemini-2.5-flash on OpenRouter, USD per million tokens; input tokens per question.
LLM_IN_PER_M, LLM_OUT_PER_M = 0.30, 2.50
INPUT_TOKENS = {"chunks": 3000, "page": 8000, "crops": 11000}


def cited_pages(answer: str) -> set[tuple[str, int]]:
    return {(d, int(p)) for d, p in CITATION.findall(answer)}


def is_no_answer(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in NO_ANSWER) and not cited_pages(answer)


def score_answers(golden: list[dict], answers: dict[str, str]) -> dict:
    n = len(golden)
    correct = no = cites = 0
    questions = {}
    for item in golden:
        answer = answers.get(item["id"], "")
        pages = cited_pages(answer)
        gold = {(a["issue_date"], int(a["page"])) for a in item["answers"]}
        ok = bool(pages & gold)
        correct += ok
        no += is_no_answer(answer)
        cites += len(pages)
        questions[item["id"]] = {"correct_citation": ok, "cited": sorted(pages)}
    div = n or 1
    return {"n": n, "cites_correct_page": correct / div, "no_answer": no / div,
            "avg_citations": cites / div, "questions": questions}


def estimate_usd(n_questions: int, variants, max_tokens: int) -> float:
    return sum(n_questions * (INPUT_TOKENS[v] * LLM_IN_PER_M + max_tokens * LLM_OUT_PER_M) / 1e6
               for v in variants)


def make_ask(settings, fts_path: Path, variant: str, images_for=None, transport=None):
    def ask(question: str, hits: list[Hit]) -> str:
        contexts = [] if variant == "chunks" else page_contexts(
            hits, fts_path, settings.page_context_pages, settings.page_context_chars)
        images = images_for(hits) if variant == "crops" and images_for else []
        resp = asyncio.run(generate(question, hits, settings, transport=transport,
                                    contexts=contexts, images=images))
        return resp.answer
    return ask


def run_variant(golden: list[dict], search: Callable[[str], list[Hit]],
                ask: Callable[[str, list[Hit]], str]) -> tuple[dict[str, str], int]:
    answers, errors = {}, 0
    for item in golden:
        try:
            answers[item["id"]] = ask(item["question"], search(item["question"]))
        except ServiceError:
            answers[item["id"]] = ""
            errors += 1
    return answers, errors


CROP_CACHE_ISSUES = 8  # rendered issues kept in memory (~5 MB each)


def local_crops(source_root: Path, max_crops: int):
    """images_for(hits) for the evaluation: renders pages straight from the source zips, no S3."""
    from app.context import SourceImage
    from pipeline.pages import crop, page_rotations, render_issue
    from pipeline.sources import find_sources, read_bytes

    sources = {s.issue_date: s for s in find_sources(Path(source_root))[0]}
    cache: dict[str, tuple[list[bytes], list[int]]] = {}

    def images_for(hits: list[Hit]) -> list[SourceImage]:
        out = []
        for rank, hit in enumerate(hits, 1):
            if len(out) >= max_crops:
                break
            if not hit.bbox or hit.issue_date not in sources:
                continue
            if hit.issue_date not in cache:
                if len(cache) >= CROP_CACHE_ISSUES:
                    cache.pop(next(iter(cache)))
                data = read_bytes(sources[hit.issue_date])
                cache[hit.issue_date] = (render_issue(data), page_rotations(data))
            pages, rotations = cache[hit.issue_date]
            if not 1 <= hit.page <= len(pages):
                continue
            try:
                jpeg = crop(pages[hit.page - 1], hit.bbox, rotation=rotations[hit.page - 1])
            except ValueError as e:  # same as the app: a bad bbox skips the image, not the question
                print(f"no crop for {hit.issue_date} p{hit.page}: {e}")
                continue
            out.append(SourceImage(rank, hit.issue_date, hit.page, jpeg))
        return out

    return images_for
