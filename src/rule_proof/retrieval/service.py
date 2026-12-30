import lancedb

from rule_proof.retrieval.embeddings import Embedder
from rule_proof.retrieval.query import (
    SearchHit,
    expand_neighbors,
    load_documents,
    rerank_hits,
    search_chunks,
    search_chunks_multi,
)
from rule_proof.retrieval.reranker import Reranker
from rule_proof.services.storage import DocumentRecord
from rule_proof.settings import RetrievalSettings


class NoRulebookResultsError(RuntimeError):
    """Raised when planned rulebook queries return no chunks."""


class RetrievalService:
    """Settings-configured rulebook retrieval over a local LanceDB store."""

    def __init__(
        self,
        settings: RetrievalSettings,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """Initialize the retrieval service.

        Args:
            settings: Retrieval and store configuration.
            embedder: Optional preloaded embedder.
            reranker: Optional preloaded reranker.
        """
        self._settings = settings
        self._embedder = embedder
        self._reranker = reranker
        self._db: lancedb.DBConnection | None = None
        self._documents: dict[str, DocumentRecord] | None = None

    def _connection(self) -> lancedb.DBConnection:
        """Return a lazily opened LanceDB connection."""
        if self._db is None:
            self._db = lancedb.connect(self._settings.db_path)
        return self._db

    def _documents_map(self) -> dict[str, DocumentRecord]:
        """Return document metadata loaded once from the store."""
        if self._documents is None:
            self._documents = load_documents(self._connection())
        return self._documents

    def _get_embedder(self) -> Embedder:
        """Return the lazily loaded embedder."""
        if self._embedder is None:
            self._embedder = Embedder.load(
                self._settings.embedding_model,
                batch_size=self._settings.embedding_batch_size,
            )
        return self._embedder

    def _get_reranker(self) -> Reranker:
        """Return the lazily loaded reranker."""
        if self._reranker is None:
            self._reranker = Reranker.load(
                self._settings.reranker_model,
                batch_size=self._settings.reranker_batch_size,
            )
        return self._reranker

    def warm(self) -> None:
        """Load the embedder, reranker, and database connection ahead of requests."""
        self._get_embedder()
        self._get_reranker()
        self._connection()

    def search(self, question: str, *, limit: int) -> list[SearchHit]:
        """Run hybrid keyword and vector search for a question.

        Args:
            question: Natural-language query text.
            limit: Maximum number of fused candidates to return.

        Returns:
            Fused hits in descending relevance order.
        """
        vector = self._get_embedder().encode_query(question)
        return search_chunks(
            self._connection(),
            question,
            vector,
            documents=self._documents_map(),
            limit=limit,
        )

    def rerank(self, question: str, hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
        """Score and order candidate hits with the cross-encoder.

        Args:
            question: Natural-language query text.
            hits: Candidate hits to rerank.
            limit: Maximum number of hits to return.

        Returns:
            Top hits in descending reranker score order.
        """
        if not hits:
            return []
        scores = self._get_reranker().score(question, [hit.text for hit in hits])
        return rerank_hits(hits, scores, limit=limit)

    def rerank_for_all_queries(
        self,
        hits: list[SearchHit],
        queries: list[str],
        *,
        limit: int,
    ) -> list[SearchHit]:
        """Score candidates against every query and keep their best score.

        Args:
            hits: Fused candidate hits to rerank.
            queries: Planned retrieval queries.
            limit: Maximum number of hits to return.

        Returns:
            Top hits in descending best-across-queries reranker score order.
        """
        if not hits or not queries:
            return []
        texts = [hit.text for hit in hits]
        score_lists = self._get_reranker().score_queries(queries, texts)
        best_scores = [max(scores) for scores in zip(*score_lists, strict=True)]
        return rerank_hits(hits, best_scores, limit=limit)

    def _expand_neighbors(self, hits: list[SearchHit]) -> list[SearchHit]:
        if self._settings.neighbor_hits == 0:
            return hits
        return expand_neighbors(
            self._connection(),
            hits,
            documents=self._documents_map(),
            limit=self._settings.neighbor_hits,
        )

    def _query(
        self,
        question: str,
        *,
        limit: int,
        candidate_limit: int,
    ) -> list[SearchHit]:
        """Search, rerank, and optionally expand neighbors for one question."""
        candidates = self.search(question, limit=max(candidate_limit, limit))
        if not candidates:
            return []
        ranked = self.rerank(question, candidates, limit=limit)
        return self._expand_neighbors(ranked)

    def query(self, question: str) -> list[SearchHit]:
        """Retrieve, rerank, and neighbor-expand chunks for one question.

        Args:
            question: Natural-language query text.

        Returns:
            Ranked hits plus neighbor chunks in document order.
        """
        return self._query(
            question,
            limit=self._settings.limit,
            candidate_limit=self._settings.candidate_limit,
        )

    def retrieve(self, queries: list[str]) -> list[SearchHit]:
        """Retrieve, fuse, rerank, and expand chunks for several planned queries.

        Args:
            queries: Rulebook search queries to run.

        Returns:
            Reranked and neighbor-expanded rulebook chunks.

        Raises:
            NoRulebookResultsError: If all queries return no chunks.
        """
        candidate_limit = max(self._settings.candidate_limit, self._settings.limit)
        vectors = self._get_embedder().encode_queries(queries)
        candidates = search_chunks_multi(
            self._connection(),
            queries,
            vectors,
            documents=self._documents_map(),
            limit=candidate_limit,
        )
        if not candidates:
            raise NoRulebookResultsError("No rulebook results found")
        top_hits = self.rerank_for_all_queries(
            candidates,
            queries,
            limit=self._settings.limit,
        )
        return self._expand_neighbors(top_hits)
