"""FastAPI backend for the Rilindja RAG system."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from qdrant_client import QdrantClient

from app.config import get_settings
from app.generation import generate
from app.models import HealthResponse, SearchRequest, SearchResponse
from app.retrieval import COLLECTION, load_embedding_model, retrieve


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    print("Loading bge-m3 embedding model...")
    app.state.model = load_embedding_model()
    print("Connecting to Qdrant...")
    app.state.qdrant = QdrantClient(
        url=settings.qdrant_url, check_compatibility=False
    )
    print("Ready.")
    yield
    app.state.qdrant.close()


app = FastAPI(title="Rilindja RAG", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    count = app.state.qdrant.count(COLLECTION).count
    return HealthResponse(
        status="ok",
        collection=COLLECTION,
        points_count=count,
    )


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    results = retrieve(
        model=app.state.model,
        client=app.state.qdrant,
        query=request.query,
        year_from=request.year_from,
        year_to=request.year_to,
        mode=request.mode,
        limit=request.limit,
    )
    return await generate(request.query, results, app.state.settings)
