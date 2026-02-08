"""Custom exceptions for the RAG inference pipeline."""


class RAGPipelineException(Exception):
    """Base exception for the RAG pipeline."""
    pass


class ImproperlyConfigured(RAGPipelineException):
    """Raised when a required configuration is missing or invalid."""
    pass
