from dataclasses import dataclass
from functools import lru_cache
from typing import Self

from sentence_transformers import CrossEncoder

from rule_proof.retrieval.device import select_device


@lru_cache(maxsize=4)
def _load_model(model_id: str) -> CrossEncoder:
    """Return a cached reranker model for a model ID."""
    return CrossEncoder(
        model_id,
        device=select_device(),
        model_kwargs={"dtype": "auto"},
    )


@dataclass(frozen=True, slots=True)
class Reranker:
    """Local cross-encoder model that scores query-chunk relevance.

    Attributes:
        model: Loaded sentence-transformers cross-encoder.
        batch_size: Batch size for reranker predictions.
    """

    model: CrossEncoder
    batch_size: int

    @classmethod
    def load(cls, model_id: str, *, batch_size: int) -> Self:
        """Load the reranker model onto the best available device.

        Args:
            model_id: Hugging Face cross-encoder model ID.
            batch_size: Batch size for reranker predictions.

        Returns:
            A ready-to-use reranker.
        """
        return cls(_load_model(model_id), batch_size)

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
        return self.score_queries([query], texts)[0]

    def score_queries(
        self,
        queries: list[str],
        texts: list[str],
    ) -> list[list[float]]:
        """Score every text against every query in one batched prediction.

        Args:
            queries: Query texts.
            texts: Candidate chunk texts.

        Returns:
            One relevance-score list per query, in query order.
        """
        if not queries or not texts:
            return []
        pairs = [(query, text) for query in queries for text in texts]
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        width = len(texts)
        return [
            [float(score) for score in scores[index * width : (index + 1) * width]]
            for index in range(len(queries))
        ]
