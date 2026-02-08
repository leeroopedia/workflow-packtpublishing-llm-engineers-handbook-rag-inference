"""
Embedding dispatcher for query vectorization.

Routes Query objects to the embedding model to produce EmbeddedQuery
objects with vector embeddings for Qdrant similarity search.
"""

from src.domain.base_vector import VectorBaseDocument
from src.domain.queries import EmbeddedQuery, Query
from src.domain.types import DataCategory
from src.models.embeddings import EmbeddingModelSingleton


class EmbeddingDispatcher:
    """Dispatches documents to the embedding model based on data category."""

    @classmethod
    def dispatch(
        cls, data_model: VectorBaseDocument | list[VectorBaseDocument]
    ) -> VectorBaseDocument | list[VectorBaseDocument]:
        """Embed one or more documents using the embedding model.

        For Query objects, this produces EmbeddedQuery instances with
        the embedding vector attached.

        Args:
            data_model: A single document or list of documents to embed.

        Returns:
            The embedded document(s).
        """
        is_list = isinstance(data_model, list)
        if not is_list:
            data_model = [data_model]

        if len(data_model) == 0:
            return []

        embedding_model = EmbeddingModelSingleton()

        # Handle Query objects specifically for the RAG pipeline
        results = []
        for model in data_model:
            if isinstance(model, Query):
                embedding = embedding_model(model.content, to_list=True)
                embedded = EmbeddedQuery(
                    id=model.id,
                    content=model.content,
                    author_id=model.author_id,
                    author_full_name=model.author_full_name,
                    metadata=model.metadata,
                    embedding=embedding,
                )
                results.append(embedded)
            else:
                # For other document types, embed the content field
                embedding = embedding_model(model.content, to_list=True)
                model_dict = model.model_dump()
                model_dict["embedding"] = embedding
                results.append(model.__class__(**model_dict))

        if not is_list:
            return results[0]
        return results
