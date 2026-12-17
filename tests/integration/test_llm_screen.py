"""`llm_screen` with the real model in ``config/models.yaml``. Run locally only:
``uv run pytest -m integration``. One abstract batch of 4 made-up papers: one model call.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest

from litsynth.agents.base import AgentDeps
from litsynth.agents.llm_screen import LlmScreen
from litsynth.agents.stages import ScreenInput, ScreenItem
from litsynth.core.models import Paper, PaperIds, ResearchBrief
from litsynth.core.settings import Settings
from litsynth.llm.config import ModelsConfig
from litsynth.llm.factory import build_chat_model

pytestmark = pytest.mark.integration

MODELS = Path(__file__).parents[2] / "config" / "models.yaml"
BRIEF = ResearchBrief(
    question="How is retrieval-augmented generation used for industrial maintenance?",
    subject="retrieval-augmented generation",
    domain="industrial maintenance",
    since=date(2023, 1, 1),
)
ON_TOPIC = Paper(
    ids=PaperIds(doi="10.5555/screen.1"),
    title="A retrieval-augmented assistant for troubleshooting industrial machinery",
    year=2024,
    venue="Journal of Manufacturing Systems",
    abstract=(
        "We present a retrieval-augmented generation system that answers maintenance "
        "technicians' questions from equipment manuals and past work orders. Evaluated on 1,200 "
        "real fault reports from a steel plant, it improves first-time fix rate by 18% over a "
        "keyword search baseline."
    ),
)
BENCHMARK = Paper(
    ids=PaperIds(doi="10.5555/screen.2"),
    title="MaintQA: a benchmark for question answering over maintenance logs",
    year=2025,
    venue="Proceedings of an industrial AI conference",
    abstract=(
        "We release MaintQA, 5,000 questions over maintenance logs of wind turbines, and compare "
        "retrieval-augmented language models against fine-tuned models on it."
    ),
)
MEDICAL = Paper(
    ids=PaperIds(doi="10.5555/screen.3"),
    title="Retrieval-augmented generation for clinical decision support in oncology",
    year=2024,
    venue="Journal of Medical Informatics",
    abstract=(
        "We apply retrieval-augmented generation to oncology guidelines to support treatment "
        "decisions, evaluated with 40 oncologists on 300 patient cases."
    ),
)
ERRATUM = Paper(
    ids=PaperIds(doi="10.5555/screen.4"),
    title="Correction to: A retrieval-augmented assistant for maintenance",
    year=2024,
    abstract="This article corrects an error in Figure 3 of the original article.",
)


async def test_model_screens_a_batch(require_settings: Callable[..., Settings]) -> None:
    settings = require_settings(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "llm_price_input_per_mtok",
        "llm_price_output_per_mtok",
    )
    spec = ModelsConfig.load(MODELS).spec_for("llm_screen")
    llm = build_chat_model(spec, settings).chat_model
    agent = LlmScreen(AgentDeps(settings=settings, llm=llm))
    papers = (ON_TOPIC, BENCHMARK, MEDICAL, ERRATUM)
    output = await agent(
        ScreenInput(brief=BRIEF, stage="abstract", items=tuple(ScreenItem(paper=p) for p in papers))
    )

    scores = {j.key: j for j in output.judgements}
    for paper in papers:
        j = scores[paper.key]
        print(f"{j.relevance} {j.type} {dict(j.conditions)} {j.subjects} | {paper.title[:50]}")
    assert set(scores) == {p.key for p in papers}
    assert scores[ON_TOPIC.key].relevance >= 4
    assert scores[BENCHMARK.key].relevance >= 3
    medical = scores[MEDICAL.key]
    assert medical.relevance <= 2 or medical.conditions.domain_match == "no"
    assert scores[ERRATUM.key].relevance <= 1
    consistent = [j for j in output.judgements if j.relevance >= 3]
    assert all(not j.conditions.failed() for j in consistent)  # a "no" would reject a 3-5
