"""
Singleton model loaders for the embedding and cross-encoder models.

EmbeddingModelSingleton wraps a SentenceTransformer for producing dense
vector embeddings of text. CrossEncoderModelSingleton wraps a CrossEncoder
for scoring query-document relevance pairs during the reranking step.
"""

from functools import cached_property
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from transformers import AutoTokenizer

from src.settings import settings

from .singleton import SingletonMeta


class EmbeddingModelSingleton(metaclass=SingletonMeta):
    """Singleton that loads and serves a SentenceTransformer embedding model."""

    def __init__(
        self,
        model_id: str = settings.TEXT_EMBEDDING_MODEL_ID,
        device: str = settings.RAG_MODEL_DEVICE,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._model = SentenceTransformer(
            self._model_id,
            device=self._device,
            cache_folder=str(cache_dir) if cache_dir else None,
        )
        self._model.eval()

    @property
    def model_id(self) -> str:
        return self._model_id

    @cached_property
    def embedding_size(self) -> int:
        """Return the dimensionality of the embedding vectors."""
        dummy_embedding = self._model.encode("")
        return dummy_embedding.shape[0]

    @property
    def max_input_length(self) -> int:
        return self._model.max_seq_length

    @property
    def tokenizer(self) -> AutoTokenizer:
        return self._model.tokenizer

    def __call__(
        self, input_text: str | list[str], to_list: bool = True
    ) -> NDArray[np.float32] | list[float] | list[list[float]]:
        """Generate embeddings for the input text.

        Args:
            input_text: A string or list of strings to embed.
            to_list: If True, return Python lists instead of numpy arrays.

        Returns:
            The embedding vector(s).
        """
        try:
            embeddings = self._model.encode(input_text)
        except Exception:
            logger.error(f"Error generating embeddings for {self._model_id=} and {input_text=}")
            return [] if to_list else np.array([])

        if to_list:
            embeddings = embeddings.tolist()
        return embeddings


class CrossEncoderModelSingleton(metaclass=SingletonMeta):
    """Singleton that loads and serves a CrossEncoder model for reranking."""

    def __init__(
        self,
        model_id: str = settings.RERANKING_CROSS_ENCODER_MODEL_ID,
        device: str = settings.RAG_MODEL_DEVICE,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._model = CrossEncoder(
            model_name=self._model_id,
            device=self._device,
        )
        self._model.model.eval()

    def __call__(self, pairs: list[tuple[str, str]], to_list: bool = True) -> NDArray[np.float32] | list[float]:
        """Score a batch of (query, document) pairs.

        Args:
            pairs: List of (query_text, document_text) tuples.
            to_list: If True, return Python list instead of numpy array.

        Returns:
            Relevance scores for each pair.
        """
        scores = self._model.predict(pairs)
        if to_list:
            scores = scores.tolist()
        return scores
