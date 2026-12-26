from dataclasses import dataclass
from functools import lru_cache
from typing import Self

from sentence_transformers import CrossEncoder


@lru_cache(maxsize=4)
def _load_model(model_id: str) -> CrossEncoder:
    """Return a cached reranker model for a model ID."""
    return CrossEncoder(model_id, model_kwargs={"dtype": "auto"})


@dataclass(frozen=True, slots=True)
class Reranker:
    """Local cross-encoder model that scores query-chunk relevance.

    Attributes:
        model: Loaded sentence-transformers cross-encoder.
    """

    model: CrossEncoder

    @classmethod
    def load(cls, model_id: str) -> Self:
        """Load the reranker model onto the best available device.

        Args:
            model_id: Hugging Face cross-encoder model ID.

        Returns:
            A ready-to-use reranker.
        """
        return cls(_load_model(model_id))

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Score each text for relevance to the query.

        Args:
            query: Query text.
            texts: Candidate chunk texts.

        Returns:
            One relevance score per input text.
        """
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=16,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]
