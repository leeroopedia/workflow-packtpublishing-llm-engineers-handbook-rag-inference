#!/usr/bin/env python3
"""
Test the RAG retrieval pipeline without running the full API server.

Sends a sample query through the retriever to verify that vector search,
query expansion, and reranking are working correctly.

Usage:
    python scripts/test_retrieval.py
    python scripts/test_retrieval.py --query "Write an article about RAG systems"
    python scripts/test_retrieval.py --mock    # skip LLM calls
    python scripts/test_retrieval.py --top-k 9
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_QUERY = """
My name is Paul Iusztin.

Could you draft a LinkedIn post discussing RAG systems?
I'm particularly interested in:
    - how RAG works
    - how it is integrated with vector DBs and large language models (LLMs).
"""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Query string to test with")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to return (default: 3)")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode (skip LLM API calls)")
    args = parser.parse_args()

    from src.rag.retriever import ContextRetriever

    logger.info("Initializing context retriever...")
    retriever = ContextRetriever(mock=args.mock)

    logger.info(f"Searching with query (top_k={args.top_k})...")
    documents = retriever.search(args.query, k=args.top_k)

    logger.info(f"Retrieved {len(documents)} documents:")
    for rank, document in enumerate(documents):
        logger.info(f"  {rank + 1}: {document}")

    logger.info("Retrieval test completed.")


if __name__ == "__main__":
    main()
