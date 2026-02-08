"""
Query domain models used throughout the RAG pipeline.

A Query wraps the user's question and carries optional metadata (author info)
extracted during the self-query step. An EmbeddedQuery adds a vector embedding.
"""

from pydantic import UUID4, Field

from src.domain.base_vector import VectorBaseDocument
from src.domain.types import DataCategory


class Query(VectorBaseDocument):
    """Represents a user query flowing through the RAG pipeline."""

    content: str
    author_id: UUID4 | None = None
    author_full_name: str | None = None
    metadata: dict = Field(default_factory=dict)

    class Config:
        category = DataCategory.QUERIES

    @classmethod
    def from_str(cls, query: str) -> "Query":
        """Create a Query from a raw string."""
        return Query(content=query.strip("\n "))

    def replace_content(self, new_content: str) -> "Query":
        """Return a copy of this query with different content, preserving metadata."""
        return Query(
            id=self.id,
            content=new_content,
            author_id=self.author_id,
            author_full_name=self.author_full_name,
            metadata=self.metadata,
        )


class EmbeddedQuery(Query):
    """A Query with a vector embedding attached."""

    embedding: list[float]

    class Config:
        category = DataCategory.QUERIES
