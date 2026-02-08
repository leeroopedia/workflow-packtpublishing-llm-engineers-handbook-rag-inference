"""
Embedded chunk domain models stored in Qdrant.

Each chunk type corresponds to a different content category (posts, articles,
repositories) and maps to its own Qdrant collection with vector indexing enabled.
"""

from abc import ABC

from pydantic import UUID4, Field

from src.domain.base_vector import VectorBaseDocument
from src.domain.types import DataCategory


class EmbeddedChunk(VectorBaseDocument, ABC):
    """Base class for all embedded content chunks."""

    content: str
    embedding: list[float] | None
    platform: str
    document_id: UUID4
    author_id: UUID4
    author_full_name: str
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def to_context(cls, chunks: list["EmbeddedChunk"]) -> str:
        """Format a list of chunks into a context string for the LLM prompt."""
        context = ""
        for i, chunk in enumerate(chunks):
            context += f"""
            Chunk {i + 1}:
            Type: {chunk.__class__.__name__}
            Platform: {chunk.platform}
            Author: {chunk.author_full_name}
            Content: {chunk.content}\n
            """
        return context


class EmbeddedPostChunk(EmbeddedChunk):
    """Embedded chunks from social media posts."""

    class Config:
        name = "embedded_posts"
        category = DataCategory.POSTS
        use_vector_index = True


class EmbeddedArticleChunk(EmbeddedChunk):
    """Embedded chunks from articles/blog posts."""

    link: str

    class Config:
        name = "embedded_articles"
        category = DataCategory.ARTICLES
        use_vector_index = True


class EmbeddedRepositoryChunk(EmbeddedChunk):
    """Embedded chunks from code repositories."""

    name: str
    link: str

    class Config:
        name = "embedded_repositories"
        category = DataCategory.REPOSITORIES
        use_vector_index = True
