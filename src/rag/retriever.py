"""
Context retriever — the RAG pipeline orchestrator.

Coordinates the full retrieval flow:
1. Self-query metadata extraction (author filtering)
2. Query expansion (multiple reformulations)
3. Parallel vector search across all content categories
4. Cross-encoder reranking
"""

import concurrent.futures

import opik
from loguru import logger
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.domain.embedded_chunks import (
    EmbeddedArticleChunk,
    EmbeddedChunk,
    EmbeddedPostChunk,
    EmbeddedRepositoryChunk,
)
from src.domain.queries import EmbeddedQuery, Query

from .embedding_dispatcher import EmbeddingDispatcher
from .query_expansion import QueryExpansion
from .reranking import Reranker
from .self_query import SelfQuery


def _flatten(nested_list: list) -> list:
    """Flatten a list of lists into a single list."""
    return [item for sublist in nested_list for item in sublist]


class ContextRetriever:
    """Orchestrates the full RAG retrieval pipeline.

    Args:
        mock: If True, skip LLM calls and return passthrough results
              (useful for testing without API keys).
    """

    def __init__(self, mock: bool = False) -> None:
        self._query_expander = QueryExpansion(mock=mock)
        self._metadata_extractor = SelfQuery(mock=mock)
        self._reranker = Reranker(mock=mock)

    @opik.track(name="ContextRetriever.search")
    def search(
        self,
        query: str,
        k: int = 3,
        expand_to_n_queries: int = 3,
    ) -> list:
        """Execute the full RAG retrieval pipeline.

        Args:
            query: The user's natural-language question.
            k: Number of final chunks to return after reranking.
            expand_to_n_queries: Number of query reformulations to generate.

        Returns:
            List of the top-K most relevant EmbeddedChunk documents.
        """
        query_model = Query.from_str(query)

        # Step 1: Extract author metadata
        query_model = self._metadata_extractor.generate(query_model)
        logger.info(
            f"Extracted author_full_name = {query_model.author_full_name} from the query.",
        )

        # Step 2: Expand query into multiple reformulations
        n_generated_queries = self._query_expander.generate(
            query_model, expand_to_n=expand_to_n_queries
        )
        logger.info(f"Generated {len(n_generated_queries)} search queries.")

        # Step 3: Parallel vector search across all categories
        with concurrent.futures.ThreadPoolExecutor() as executor:
            search_tasks = [
                executor.submit(self._search, _query_model, k)
                for _query_model in n_generated_queries
            ]
            n_k_documents = [
                task.result()
                for task in concurrent.futures.as_completed(search_tasks)
            ]
            n_k_documents = _flatten(n_k_documents)
            n_k_documents = list(set(n_k_documents))

        logger.info(f"{len(n_k_documents)} documents retrieved successfully")

        # Step 4: Rerank and select top-K
        if len(n_k_documents) > 0:
            k_documents = self.rerank(query, chunks=n_k_documents, keep_top_k=k)
        else:
            k_documents = []

        return k_documents

    def _search(self, query: Query, k: int = 3) -> list[EmbeddedChunk]:
        """Search all content categories for a single query.

        Args:
            query: A single (possibly expanded) query.
            k: Total number of results across all categories.

        Returns:
            Combined list of matching chunks from all categories.
        """
        assert k >= 3, "k should be >= 3"

        def _search_data_category(
            data_category_odm: type[EmbeddedChunk], embedded_query: EmbeddedQuery
        ) -> list[EmbeddedChunk]:
            if embedded_query.author_id:
                query_filter = Filter(
                    must=[
                        FieldCondition(
                            key="author_id",
                            match=MatchValue(value=str(embedded_query.author_id)),
                        )
                    ]
                )
            else:
                query_filter = None

            return data_category_odm.search(
                query_vector=embedded_query.embedding,
                limit=k // 3,
                query_filter=query_filter,
            )

        # Embed the query for vector search
        embedded_query: EmbeddedQuery = EmbeddingDispatcher.dispatch(query)

        post_chunks = _search_data_category(EmbeddedPostChunk, embedded_query)
        articles_chunks = _search_data_category(EmbeddedArticleChunk, embedded_query)
        repositories_chunks = _search_data_category(EmbeddedRepositoryChunk, embedded_query)

        return post_chunks + articles_chunks + repositories_chunks

    def rerank(
        self, query: str | Query, chunks: list[EmbeddedChunk], keep_top_k: int
    ) -> list[EmbeddedChunk]:
        """Rerank chunks using the cross-encoder model.

        Args:
            query: The original query (string or Query object).
            chunks: Candidate chunks to rerank.
            keep_top_k: Number of top results to keep.

        Returns:
            The top-K chunks sorted by cross-encoder relevance.
        """
        if isinstance(query, str):
            query = Query.from_str(query)

        reranked_documents = self._reranker.generate(
            query=query, chunks=chunks, keep_top_k=keep_top_k
        )
        logger.info(f"{len(reranked_documents)} documents reranked successfully.")

        return reranked_documents
