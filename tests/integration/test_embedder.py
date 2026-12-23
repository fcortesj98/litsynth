"""The real embedding model and index. Run locally only: ``uv run pytest -m integration``.

The first run downloads the model of ``config/retrieval.yaml``.
"""

from pathlib import Path

import pytest

from litsynth.core.models import Paper
from litsynth.parsing import parse_text
from litsynth.retrieval.config import RetrievalConfig
from litsynth.retrieval.embedder import SentenceTransformerEmbedder
from litsynth.retrieval.index import PassageIndex, signature
from litsynth.storage.passages import LancePassageStore
from litsynth.storage.registry import PaperRegistry, StoredText

pytestmark = pytest.mark.integration

CONFIG = Path(__file__).parents[2] / "config"
TEXT = """## Methods

The vessel is cooled with water. Its temperature is read every minute.

## Results

The neural network was wrong by 2 % on average.

## Conclusion

Farmers accepted the new irrigation schedule."""


def test_a_question_in_other_words_finds_its_passage(tmp_path: Path) -> None:
    config = RetrievalConfig.load(CONFIG / "retrieval.yaml")
    embedder = SentenceTransformerEmbedder(config.embedding)
    with PaperRegistry() as registry:
        [saved] = registry.record([Paper(title="A study")], registry.start_run("q"))
        registry.save_texts({saved.paper_id: StoredText(parse_text(TEXT), "arxiv")})
        store = LancePassageStore(tmp_path / "p", signature=signature(config, embedder))
        index = PassageIndex(registry, store, embedder, config)
        assert index.sync() == 1
        best = index.search("How accurate is the deep learning model?")[0]
    assert (best.passage.section, "keywords" in best.places) == ("Results", False)
