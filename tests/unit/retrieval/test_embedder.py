"""The sentence-transformers embedder, with a stand-in for the library: no download."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import pytest

from litsynth.core.errors import RetrievalError
from litsynth.retrieval.config import EmbeddingConfig
from litsynth.retrieval.embedder import SentenceTransformerEmbedder


class FakeModel:
    loads: ClassVar[list[dict[str, Any]]] = []
    on_disk: ClassVar[bool] = True
    online: ClassVar[bool] = True

    def __init__(self, name: str, **options: Any) -> None:
        self.loads.append({"name": name} | options)
        if not (self.on_disk if options.get("local_files_only") else self.online):
            raise OSError("no such model")
        self.encoded: list[tuple[list[str], dict[str, Any]]] = []

    def tokenizer(self, texts: list[str], **options: Any) -> dict[str, Any]:
        return {"input_ids": [text.split() for text in texts]}

    def encode(self, texts: list[str], **options: Any) -> list[list[float]]:
        self.encoded.append((texts, options))
        return [[1, 0] for _ in texts]


@pytest.fixture(autouse=True)
def library(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("sentence_transformers")
    vars(module).update(SentenceTransformer=FakeModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    logging = ModuleType("transformers.utils.logging")
    vars(logging).update(disable_progress_bar=lambda: None)
    for name in ("transformers", "transformers.utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "transformers.utils.logging", logging)
    monkeypatch.setattr(FakeModel, "loads", [])


def make(**config: Any) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(EmbeddingConfig(model="m", revision="r", **config))


def test_the_model_is_loaded_once_and_only_when_needed() -> None:
    embedder = make()
    assert (embedder.name, embedder.count_tokens([])) == ("m@r", [])
    assert FakeModel.loads == []
    assert embedder.count_tokens(["one two", "three"]) == [2, 1]
    embedder.embed_passages(["a"])
    assert FakeModel.loads == [
        {"name": "m", "revision": "r", "device": "cpu", "local_files_only": True}
    ]


def test_only_queries_get_the_prefix() -> None:
    embedder = make(query_prefix="Find: ", batch_size=8)
    assert embedder.embed_passages(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert embedder.embed_query("pumps") == [1.0, 0.0]
    encoded = embedder._model.encoded  # type: ignore[attr-defined]
    assert [texts for texts, _ in encoded] == [["a", "b"], ["Find: pumps"]]
    assert SimpleNamespace(**encoded[0][1]).batch_size == 8
    assert all(options["normalize_embeddings"] for _, options in encoded)


def test_a_missing_model_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeModel, "on_disk", False)
    make().embed_query("pumps")
    assert [load.get("local_files_only", False) for load in FakeModel.loads] == [True, False]


def test_a_model_that_cannot_be_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FakeModel, "on_disk", False)
    monkeypatch.setattr(FakeModel, "online", False)
    with pytest.raises(RetrievalError, match="cannot load the embedding model 'm'"):
        make().embed_query("pumps")
