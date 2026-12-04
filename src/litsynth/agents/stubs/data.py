"""Fictional sample papers returned by `StubSearch`.

They use the reserved ``10.5555`` DOI prefix and exercise every path of the skeleton: a
preprint and its published version (deduplicated), an old paper (rejected by the pre-filter
when ``since`` is 2006 or later), a paper with no abstract (ambiguous), and a closed-access
paper (no text, so ``no_pdf``).
"""

from litsynth.core.models import Author, Paper, PaperIds

_ABSTRACT = (
    "We evaluate retrieval-augmented generation on maintenance logs from rotating equipment. "
    "A retriever over work orders and manuals grounds a language model that drafts fault "
    "diagnoses. On a benchmark of 1,200 annotated incidents, grounding reduces unsupported "
    "statements and improves diagnosis accuracy over a non-retrieval baseline. We release the "
    "benchmark and discuss limits for safety-critical use."
)

SAMPLE_PAPERS: tuple[Paper, ...] = (
    Paper(
        ids=PaperIds(doi="10.5555/litsynth.0001"),
        title="Retrieval-augmented generation for industrial maintenance logs",
        authors=(Author(name="Ada Example"), Author(name="Ben Sample")),
        year=2023,
        venue="Journal of Example Engineering",
        publication_type="journal-article",
        abstract=_ABSTRACT,
        is_peer_reviewed=True,
        is_open_access=True,
        sources=frozenset({"stub"}),
    ),
    Paper(
        ids=PaperIds(arxiv="2210.00001"),
        title="Retrieval-Augmented Generation for Industrial Maintenance Logs",
        authors=(Author(name="Ada Example"),),
        year=2022,
        publication_type="preprint",
        abstract=_ABSTRACT,
        is_open_access=True,
        sources=frozenset({"stub"}),
    ),
    Paper(
        ids=PaperIds(doi="10.5555/litsynth.0002"),
        title="Knowledge graphs for fault diagnosis in wind turbines",
        authors=(Author(name="Chen Placeholder"),),
        year=2021,
        venue="Proceedings of the Example Conference",
        publication_type="proceedings-article",
        abstract=(
            "A knowledge graph built from maintenance reports links symptoms, components and "
            "repairs, and a graph query layer ranks likely faults for new incidents."
        ),
        is_peer_reviewed=True,
        is_open_access=False,
        sources=frozenset({"stub"}),
    ),
    Paper(
        ids=PaperIds(doi="10.5555/litsynth.0003"),
        title="Expert systems for maintenance planning",
        authors=(Author(name="Dana Oldfield"),),
        year=2005,
        venue="Example Review of Operations",
        publication_type="journal-article",
        abstract="Rule-based expert systems schedule preventive maintenance tasks.",
        is_peer_reviewed=True,
        sources=frozenset({"stub"}),
    ),
    Paper(
        ids=PaperIds(doi="10.5555/litsynth.0004"),
        title="Notes on retrieval for maintenance teams",
        authors=(Author(name="Eli Draft"),),
        year=2024,
        publication_type="posted-content",
        sources=frozenset({"stub"}),
    ),
)
