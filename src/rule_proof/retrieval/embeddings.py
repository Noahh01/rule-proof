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
        batch_size: Batch size for embedding requests.
    """

    model: SentenceTransformer
    batch_size: int

    @classmethod
    def load(cls, model_id: str, *, batch_size: int) -> Self:
        """Load the embedding model onto the best available device.

        Args:
            model_id: Hugging Face sentence-transformer model ID.
            batch_size: Batch size for embedding requests.

        Returns:
            A ready-to-use embedder.
        """
        return cls(_load_model(model_id), batch_size)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into normalized 1024-dimensional vectors.

        Args:
            texts: Texts to embed.

        Returns:
            One normalized vector per input text.
        """
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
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
            batch_size=self.batch_size,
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
