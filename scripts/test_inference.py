#!/usr/bin/env python3
"""
Test the full RAG inference pipeline end-to-end.

Sends a query through the complete pipeline (retrieval + LLM generation)
and prints the generated answer.

Usage:
    python scripts/test_inference.py
    python scripts/test_inference.py --query "Write an article about transformers"

Prerequisites:
    - Qdrant running with embedded chunks populated
    - SageMaker endpoint deployed and active
    - OpenAI API key configured (for self-query and query expansion)
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--query",
        default="Write a LinkedIn post about advanced RAG techniques.",
        help="Query to send through the pipeline",
    )
    args = parser.parse_args()

    from src.domain.embedded_chunks import EmbeddedChunk
    from src.inference import InferenceExecutor, LLMInferenceSagemakerEndpoint
    from src.rag.retriever import ContextRetriever
    from src.settings import settings

    logger.info("Initializing retriever...")
    retriever = ContextRetriever(mock=False)

    logger.info("Searching for relevant context...")
    documents = retriever.search(args.query, k=3)
    context = EmbeddedChunk.to_context(documents)
    logger.info(f"Retrieved {len(documents)} chunks as context")

    logger.info("Invoking LLM via SageMaker endpoint...")
    llm = LLMInferenceSagemakerEndpoint(
        endpoint_name=settings.SAGEMAKER_ENDPOINT_INFERENCE,
        inference_component_name=None,
    )
    answer = InferenceExecutor(llm, args.query, context).execute()

    logger.info("=" * 60)
    logger.info("ANSWER:")
    logger.info("=" * 60)
    print(answer)
    logger.info("=" * 60)
    logger.info("Inference test completed.")


if __name__ == "__main__":
    main()
