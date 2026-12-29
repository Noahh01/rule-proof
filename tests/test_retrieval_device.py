import pytest

from rule_proof.retrieval import device, embeddings, reranker


def test_select_device_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: True)

    assert device.select_device() == "cuda"


def test_select_device_falls_back_to_mps_then_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(device.torch.backends.mps, "is_available", lambda: True)
    assert device.select_device() == "mps"

    monkeypatch.setattr(device.torch.backends.mps, "is_available", lambda: False)
    assert device.select_device() == "cpu"


def test_embedder_and_reranker_pass_selected_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, str]] = []

    class FakeModel:
        def __init__(self, model_id: str, *, device: str, model_kwargs: dict[str, object]) -> None:
            assert model_kwargs == {"dtype": "auto"}
            captured.append((model_id, device))

    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(reranker, "CrossEncoder", FakeModel)
    monkeypatch.setattr(embeddings, "select_device", lambda: "cuda")
    monkeypatch.setattr(reranker, "select_device", lambda: "cuda")
    embeddings._load_model.cache_clear()
    reranker._load_model.cache_clear()

    embeddings._load_model("embed-test")
    reranker._load_model("rerank-test")

    assert captured == [("embed-test", "cuda"), ("rerank-test", "cuda")]
