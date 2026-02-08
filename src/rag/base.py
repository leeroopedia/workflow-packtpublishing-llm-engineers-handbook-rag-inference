"""Abstract base classes for RAG pipeline components."""

from abc import ABC, abstractmethod
from typing import Any

from langchain.prompts import PromptTemplate
from pydantic import BaseModel

from src.domain.queries import Query


class PromptTemplateFactory(ABC, BaseModel):
    """Factory for creating LangChain prompt templates."""

    @abstractmethod
    def create_template(self) -> PromptTemplate:
        pass


class RAGStep(ABC):
    """Abstract base for a single step in the RAG pipeline."""

    def __init__(self, mock: bool = False) -> None:
        self._mock = mock

    @abstractmethod
    def generate(self, query: Query, *args, **kwargs) -> Any:
        pass
