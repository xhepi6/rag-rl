"""
Embed all processed chunks with bge-m3 (dense + sparse) and upload to Qdrant.

Usage:
  uv run python scripts/embed_and_store.py
  # or via Docker:
  docker compose run app uv run python scripts/embed_and_store.py
"""

import os
from pathlib import Path

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models

from pipeline.store import read_issue

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = "rilindja"
DENSE_DIM = 1024
ENCODE_BATCH = 64
UPLOAD_BATCH = 100


def load_chunks() -> list[dict]:
    chunks = []
    for path in sorted(PROCESSED_DIR.rglob("*.json.gz")):
        chunks.extend(read_issue(path))
    return chunks


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {PROCESSED_DIR}")

    print("Loading bge-m3 model (first run downloads ~2.3GB)...")
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    texts = [c["text_clean"] for c in chunks]
    print(f"Encoding {len(texts)} chunks (batch_size={ENCODE_BATCH})...")
    output = model.encode(
        texts,
        batch_size=ENCODE_BATCH,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense_vecs = output["dense_vecs"]
    sparse_weights = output["lexical_weights"]
    print("Encoding complete")

    print(f"Connecting to Qdrant at {QDRANT_URL}")
    client = QdrantClient(url=QDRANT_URL)

    if client.collection_exists(COLLECTION):
        print(f"Dropping existing collection '{COLLECTION}'")
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(),
        },
    )
    print(f"Created collection '{COLLECTION}'")

    # Build and upload points in batches
    points = []
    for i, chunk in enumerate(chunks):
        sw = sparse_weights[i]
        points.append(
            models.PointStruct(
                id=i,
                vector={
                    "dense": dense_vecs[i].tolist(),
                    "sparse": models.SparseVector(
                        indices=list(sw.keys()),
                        values=list(sw.values()),
                    ),
                },
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "issue_date": chunk["issue_date"],
                    "year": int(chunk["issue_date"][:4]),
                    "page": chunk["page"],
                    "block_index": chunk["block_index"],
                    "column": chunk["column"],
                    "bbox": chunk["bbox"],
                    "text_raw": chunk["text_raw"],
                    "text_clean": chunk["text_clean"],
                },
            )
        )

    for i in range(0, len(points), UPLOAD_BATCH):
        batch = points[i : i + UPLOAD_BATCH]
        client.upsert(collection_name=COLLECTION, points=batch)
        uploaded = min(i + UPLOAD_BATCH, len(points))
        print(f"  Uploaded {uploaded}/{len(points)}")

    count = client.count(COLLECTION).count
    print(f"\nDone. Collection '{COLLECTION}' has {count} points.")


if __name__ == "__main__":
    main()
