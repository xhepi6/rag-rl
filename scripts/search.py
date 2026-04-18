"""
Search the Rilindja archive via hybrid (dense + sparse) retrieval.

Usage:
  uv run python scripts/search.py "Tito"
  uv run python scripts/search.py "plani pesëvjeçar" --mode dense
  uv run python scripts/search.py "Kosovë" --year-from 1980 --limit 10
"""

import argparse

from app.retrieval import load_embedding_model, retrieve

QDRANT_URL = "http://localhost:6333"


def main():
    parser = argparse.ArgumentParser(description="Search the Rilindja archive")
    parser.add_argument("query", help="Search query text")
    parser.add_argument("--limit", "-k", type=int, default=5)
    parser.add_argument(
        "--mode", choices=["hybrid", "dense", "sparse"], default="hybrid"
    )
    parser.add_argument("--year-from", type=int, help="Earliest year (e.g. 1980)")
    parser.add_argument("--year-to", type=int, help="Latest year (e.g. 1988)")
    args = parser.parse_args()

    print("Loading bge-m3 model...")
    model = load_embedding_model()

    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL)

    results = retrieve(
        model, client, args.query, args.year_from, args.year_to, args.mode, args.limit
    )

    print(f"\nResults for: '{args.query}' (mode: {args.mode})\n")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        text = r.text_clean.replace("\n", " ")[:200]
        print(f"\n{i}. [{r.issue_date} p.{r.page}] score={r.score:.4f}")
        print(f"   {text}")

    if not results:
        print("No results found.")


if __name__ == "__main__":
    main()
