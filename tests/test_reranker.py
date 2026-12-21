from rule_proof.retrieval.reranker import Reranker


class _FakeCrossEncoder:
    def __init__(self) -> None:
        self.inputs: list[tuple[str, str]] = []

    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        self.inputs = list(inputs)
        return [0.25, 0.75]


def test_reranker_scores_query_text_pairs_as_floats() -> None:
    model = _FakeCrossEncoder()
    reranker = Reranker(model=model)  # type: ignore[arg-type]

    scores = reranker.score("hip-drop", ["first", "second"])

    assert model.inputs == [("hip-drop", "first"), ("hip-drop", "second")]
    assert scores == [0.25, 0.75]


def test_reranker_returns_no_scores_for_no_texts() -> None:
    reranker = Reranker(model=_FakeCrossEncoder())  # type: ignore[arg-type]

    assert reranker.score("query", []) == []
