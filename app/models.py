from typing import Literal

from pydantic import BaseModel, Field, model_validator

MIN_YEAR, MAX_YEAR = 1945, 1990


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    year_from: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR)
    year_to: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR)
    limit: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "dense", "keyword"] = "hybrid"

    @model_validator(mode="after")
    def _check(self):
        if not self.query.strip():
            raise ValueError("query must not be blank")
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from must be <= year_to")
        return self


class Source(BaseModel):
    rank: int
    date: str
    page: int
    text_excerpt: str
    score: float
    page_image_url: str | None = None


class SearchResponse(BaseModel):
    answer: str
    sources: list[Source]
    query: str


class ShareRequest(SearchRequest):
    answer: str
    sources: list[Source] = Field(max_length=20)


class ShareResponse(BaseModel):
    id: str


class HealthResponse(BaseModel):
    status: str
    vector_index: str
    keyword_index: bool
    llm_configured: bool
    questions_today: int
    daily_cap: int
