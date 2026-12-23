"""Turn texts into vectors with a local open-weight model (ADR 0021).

`Embedder` is the interface. `SentenceTransformerEmbedder` loads its libraries and the model only
when it is first used, since that takes seconds: commands that need no vectors stay fast.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from litsynth.core.errors import RetrievalError
from litsynth.retrieval.config import EmbeddingConfig

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

Vector = list[float]


class Embedder(Protocol):
    """A model whose vectors have length 1, so nearer means more similar in meaning."""

    @property
    def name(self) -> str:
        """The exact model: vectors of two names must never be compared."""
        ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class SentenceTransformerEmbedder:
    """An `Embedder` that runs a sentence-transformers model on the processor."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._loaded: SentenceTransformer | None = None

    @property
    def name(self) -> str:
        return f"{self._config.model}@{self._config.revision or 'latest'}"

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        encoded = self._model.tokenizer(
            list(texts), add_special_tokens=False, truncation=False, verbose=False
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> Vector:
        return self._encode([self._config.query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> list[Vector]:
        vectors = self._model.encode(
            texts,
            batch_size=self._config.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in vector] for vector in vectors]

    @property
    def _model(self) -> "SentenceTransformer":
        if self._loaded is None:
            self._loaded = self._load()
        return self._loaded

    def _load(self) -> "SentenceTransformer":
        """The model from this computer, or downloaded from Hugging Face the first time."""
        from sentence_transformers import SentenceTransformer
        from transformers.utils.logging import disable_progress_bar

        disable_progress_bar()  # one for each load, even from this computer
        name, revision = self._config.model, self._config.revision
        try:
            try:  # without asking the network whether there is something newer
                return SentenceTransformer(
                    name, revision=revision, device="cpu", local_files_only=True
                )
            except (OSError, ValueError):
                return SentenceTransformer(name, revision=revision, device="cpu")
        except (OSError, ValueError) as error:
            raise RetrievalError(
                f"cannot load the embedding model {name!r}: {error}. It is downloaded from "
                "Hugging Face the first time, which needs a connection"
            ) from error
