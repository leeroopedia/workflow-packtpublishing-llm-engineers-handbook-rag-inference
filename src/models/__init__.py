"""Singleton model loaders for embedding and cross-encoder models."""

from .embeddings import CrossEncoderModelSingleton, EmbeddingModelSingleton

__all__ = ["EmbeddingModelSingleton", "CrossEncoderModelSingleton"]
