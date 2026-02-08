"""
Cross-encoder reranking step.

After retrieving candidate chunks via vector similarity, this step uses
a cross-encoder model to produce more accurate relevance scores and
select the top-K most relevant results.
"""

import opik

from src.domain.embedded_chunks import EmbeddedChunk
from src.domain.queries import Query
from src.models.embeddings import CrossEncoderModelSingleton

from .base import RAGStep


class Reranker(RAGStep):
    """Rerank retrieved chunks using a cross-encoder model."""

    def __init__(self, mock: bool = False) -> None:
        super().__init__(mock=mock)
        self._model = CrossEncoderModelSingleton()

    @opik.track(name="Reranker.generate")
    def generate(self, query: Query, chunks: list[EmbeddedChunk], keep_top_k: int) -> list[EmbeddedChunk]:
        """Score and rerank chunks by relevance to the query.

        Args:
            query: The original user query.
            chunks: Candidate chunks from the vector search.
            keep_top_k: Number of top results to retain.

        Returns:
            The top-K chunks sorted by cross-encoder relevance score.
        """
        if self._mock:
            return chunks

        query_doc_tuples = [(query.content, chunk.content) for chunk in chunks]
        scores = self._model(query_doc_tuples)

        scored_query_doc_tuples = list(zip(scores, chunks, strict=False))
        scored_query_doc_tuples.sort(key=lambda x: x[0], reverse=True)

        reranked_documents = scored_query_doc_tuples[:keep_top_k]
        reranked_documents = [doc for _, doc in reranked_documents]

        return reranked_documents
