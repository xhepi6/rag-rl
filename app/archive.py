"""Browsing the archive without a question: on this day, one issue page by page, page scans.

Everything but the scan downloads comes from the keyword index on the server, so it costs
nothing. A scan is a redirect to a signed S3 URL (signed locally); the browser's download is
the S3 cost, so scans have their own per-client rate limit and daily cap."""

import asyncio
import logging
import re
import sqlite3
from datetime import date as Date

from fastapi import FastAPI, Path, Query, Request
from fastapi.responses import RedirectResponse

from app.config import Settings
from app.errors import ServiceError
from app.limits import DailyCap, RateLimiter, client_ip
from app.scans import URL_EXPIRES, page_url
from pipeline import fts

log = logging.getLogger(__name__)

DATE = r"^\d{4}-\d{2}-\d{2}$"
MAX_PAGE = 200
HEADLINES_PER_ISSUE = 3
# The masthead and dateline repeat on every front page: the paper's name, price, date, city.
MASTHEAD = re.compile(r"\bORGANI?\b|LIDHJES SOC|\bÇMIMI?\b|"
                      r"\b(JANAR|SHKURT|MARS|PRILL|MAJ|QERSHOR|KORRIK|GUSHT|SHTATOR|TETOR|NËNTOR|DHJETOR)\w*"
                      r" 1[89]\d\d\b")
SPLIT_WORD = re.compile(r"(\w)- (\w)")  # "BEO- GRAD": a word hyphenated at a line break
OCR_EDGES ="-—–.,:;'\"“”„«»‚’ "


def headlines(chunks: list[dict], limit: int = HEADLINES_PER_ISSUE) -> list[str]:
    """Article titles on a page: the capitalised first line of a chunk, once each.

    Chunks start with their article's headline (phase 4); mastheads and continuations
    without one have no capitalised first line of their own."""
    found: list[str] = []
    for chunk in chunks:
        first, sep, _ = chunk["text"].partition("\n")
        first = SPLIT_WORD.sub(r"\1\2", " ".join(first.split())).strip(OCR_EDGES)
        letters = [c for c in first if c.isalpha()]
        words = [w for w in first.split() if any(c.isalpha() for c in w)]
        if not sep or len(words) < 3 or len(first) > 120 or MASTHEAD.search(first):
            continue
        if sum(c.isupper() for c in letters) / len(letters) < 0.8 or first in found:
            continue
        found.append(first)
        if len(found) == limit:
            break
    return found


def _day(value: str) -> str:
    try:
        d = Date.fromisoformat(value)
    except ValueError:
        raise ServiceError(422, "not a date") from None
    if not fts.FIRST_YEAR <= d.year <= fts.LAST_YEAR:
        raise ServiceError(422, f"the archive covers {fts.FIRST_YEAR}-{fts.LAST_YEAR}")
    return value


def add_archive_routes(app: FastAPI, settings: Settings, scans_client) -> None:
    scan_limiter = RateLimiter(settings.scan_rate_per_minute)
    scan_cap = DailyCap(settings.daily_scan_cap)
    on_this_day: dict[tuple[int, int], list[dict]] = {}

    async def read(fn, *args):
        path = settings.fts_path
        if path is None or not path.is_file():  # sqlite would create an empty file
            raise ServiceError(503, "the archive index is not available")
        try:
            return await asyncio.to_thread(fn, path, *args)
        except sqlite3.Error as e:
            log.warning("archive lookup failed: %s", e)
            raise ServiceError(503, "the archive index is not available") from None

    @app.get("/today")
    async def today(month: int = Query(ge=1, le=12), day: int = Query(ge=1, le=31)):
        try:
            Date(2000, month, day)  # a leap year: 29 February is a day of the year
        except ValueError:
            raise ServiceError(422, "no such day") from None

        def front_pages(path):
            return [{"date": d, "headlines": headlines(fts.page_chunks(path, d, 1))}
                    for d in fts.issues_on_day(path, month, day)]

        # The index only changes with a deploy, which restarts the app: at most 366 entries.
        if (month, day) not in on_this_day:
            on_this_day[month, day] = await read(front_pages)
        return {"month": month, "day": day, "issues": on_this_day[month, day]}

    @app.get("/issue/{issue_date}")
    async def issue(issue_date: str = Path(pattern=DATE)):
        _day(issue_date)

        def info(path):
            prev, nxt = fts.adjacent_issues(path, issue_date)
            return {"date": issue_date, "pages": fts.issue_pages(path, issue_date), "prev": prev, "next": nxt}

        return await read(info)

    @app.get("/scan/{issue_date}/{page}")
    async def scan(request: Request, issue_date: str = Path(pattern=DATE),
                   page: int = Path(ge=1, le=MAX_PAGE)):
        _day(issue_date)
        if not settings.pages_bucket:
            raise ServiceError(503, "page scans are not configured")
        if page > await read(fts.issue_pages, issue_date):
            raise ServiceError(404, "no such page")
        if not scan_limiter.allow(client_ip(request)):
            raise ServiceError(429, "too many pages, try again in a minute")
        if not scan_cap.take():
            raise ServiceError(429, "the daily page limit is reached, try again tomorrow")
        url = page_url(scans_client(), settings.pages_bucket, issue_date, page)
        # The browser reuses the redirect while the signed URL is valid instead of asking again.
        return RedirectResponse(url, status_code=307,
                                headers={"Cache-Control": f"private, max-age={URL_EXPIRES - 300}"})
