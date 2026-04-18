"""Shared retrieval logic for hybrid search over the Rilindja collection."""

from dataclasses import dataclass

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

COLLECTION = "rilindja"


@dataclass
class RetrievalResult:
    chunk_id: str
    issue_date: str
    page: int
    text_clean: str
    score: float


def load_embedding_model() -> BGEM3FlagModel:
    return BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)


def encode_query(
    model: BGEM3FlagModel, query: str
) -> tuple[list[float], models.SparseVector]:
    output = model.encode(
        [query],
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense_vec = output["dense_vecs"][0].tolist()
    sw = output["lexical_weights"][0]
    sparse_vec = models.SparseVector(
        indices=list(sw.keys()),
        values=list(sw.values()),
    )
    return dense_vec, sparse_vec


def build_filter(
    year_from: int | None = None, year_to: int | None = None
) -> models.Filter | None:
    conditions = []
    if year_from is not None:
        conditions.append(
            models.FieldCondition(key="year", range=models.Range(gte=year_from))
        )
    if year_to is not None:
        conditions.append(
            models.FieldCondition(key="year", range=models.Range(lte=year_to))
        )
    return models.Filter(must=conditions) if conditions else None


def search(
    client: QdrantClient,
    dense_vec: list[float],
    sparse_vec: models.SparseVector,
    search_filter: models.Filter | None,
    mode: str,
    limit: int,
) -> list:
    if mode == "hybrid":
        result = client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    limit=limit * 4,
                    filter=search_filter,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    limit=limit * 4,
                    filter=search_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )
    elif mode == "dense":
        result = client.query_points(
            collection_name=COLLECTION,
            query=dense_vec,
            using="dense",
            limit=limit,
            query_filter=search_filter,
        )
    else:  # sparse
        result = client.query_points(
            collection_name=COLLECTION,
            query=sparse_vec,
            using="sparse",
            limit=limit,
            query_filter=search_filter,
        )
    return result.points


def retrieve(
    model: BGEM3FlagModel,
    client: QdrantClient,
    query: str,
    year_from: int | None = None,
    year_to: int | None = None,
    mode: str = "hybrid",
    limit: int = 5,
) -> list[RetrievalResult]:
    dense_vec, sparse_vec = encode_query(model, query)
    search_filter = build_filter(year_from, year_to)
    points = search(client, dense_vec, sparse_vec, search_filter, mode, limit)
    return [
        RetrievalResult(
            chunk_id=p.payload["chunk_id"],
            issue_date=p.payload["issue_date"],
            page=p.payload["page"],
            text_clean=p.payload["text_clean"],
            score=p.score,
        )
        for p in points
    ]
