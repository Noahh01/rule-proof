from dataclasses import dataclass
from functools import lru_cache
from typing import Self

from sentence_transformers import SentenceTransformer

from rule_proof.retrieval.device import select_device

VECTOR_DIM = 1024


@lru_cache(maxsize=4)
def _load_model(model_id: str) -> SentenceTransformer:
    """Return a cached embedding model for a model ID."""
    return SentenceTransformer(
        model_id,
        device=select_device(),
        model_kwargs={"dtype": "auto"},
    )


@dataclass(frozen=True, slots=True)
class Embedder:
    """Local Harrier sentence-embedding model.

    Attributes:
        model: Loaded sentence-transformers model.
    """

    model: SentenceTransformer

    @classmethod
    def load(cls, model_id: str) -> Self:
        """Load the embedding model onto the best available device.

        Args:
            model_id: Hugging Face sentence-transformer model ID.

        Returns:
            A ready-to-use embedder.
        """
        return cls(_load_model(model_id))

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into normalized 1024-dimensional vectors.

        Args:
            texts: Texts to embed.

        Returns:
            One normalized vector per input text.
        """
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        """Encode search queries into normalized vectors.

        Args:
            texts: Query texts.

        Returns:
            One normalized query embedding vector per input text.
        """
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=32,
            prompt_name="web_search_query",
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_query(self, text: str) -> list[float]:
        """Encode a search query into a normalized vector.

        Args:
            text: Query text.

        Returns:
            Normalized query embedding vector.
        """
        return self.encode_queries([text])[0]
