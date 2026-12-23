"""A stand-in for the embedding model in unit tests: no download, the same vectors every time."""

import math
import zlib
from collections.abc import Mapping, Sequence


class FakeEmbedder:
    """Texts that share words have close vectors. ``synonyms`` gives two words one meaning."""

    dimension = 64

    def __init__(self, synonyms: Mapping[str, str] | None = None, *, name: str = "fake") -> None:
        self.name = name
        self.embedded: list[str] = []
        self._synonyms = dict(synonyms or {})

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded += texts
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for raw in text.lower().split():
            word = raw.strip(".,:;?!()")
            word = self._synonyms.get(word, word)
            vector[zlib.crc32(word.encode()) % self.dimension] += 1.0
        length = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / length for x in vector]
