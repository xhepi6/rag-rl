from typing import Literal

from pydantic import BaseModel


class SearchRequest(BaseModel):
    query: str
    year_from: int | None = None
    year_to: int | None = None
    limit: int = 5
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"


class Source(BaseModel):
    date: str
    page: int
    text_excerpt: str
    score: float


class SearchResponse(BaseModel):
    answer: str
    sources: list[Source]
    query: str


class HealthResponse(BaseModel):
    status: str
    collection: str
    points_count: int
