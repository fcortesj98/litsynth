"""Command-line interface: ``litsynth run``, ``agents``, ``texts`` and ``find``.

The report goes to stdout (or ``--out``); progress, the screening summary and the usage table
go to stderr, so ``litsynth run "..." > report.md`` works.

Exit codes: 0 completed, 2 configuration error, 3 stopped by the cost cap (partial report
written), 4 LLM authentication error, 5 screening failed (the model's answers could not be
used), 6 no source could be searched.
"""

import asyncio
import contextlib
import io
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import IntEnum
from pathlib import Path
from typing import Annotated, Any, cast, get_args

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from litsynth.agents.pipeline import PipelineConfig
from litsynth.agents.registry import AgentRegistry
from litsynth.agents.stages import DEFAULT_MAX_RESULTS
from litsynth.core.brief import build_brief, load_brief
from litsynth.core.errors import (
    AgentError,
    BriefError,
    LLMAuthenticationError,
    LLMConfigError,
    RegistryError,
    RetrievalError,
    ScreeningError,
    SearchError,
    SourceConfigError,
)
from litsynth.core.models import ResearchBrief, SectionKind
from litsynth.core.settings import Settings, load_settings
from litsynth.graph.runner import RunResult, run_pipeline
from litsynth.llm.usage import UsageReport
from litsynth.output.markdown import render_markdown
from litsynth.retrieval.config import RetrievalConfig
from litsynth.retrieval.embedder import SentenceTransformerEmbedder
from litsynth.retrieval.index import Hit, PassageIndex, signature
from litsynth.storage.passages import LancePassageStore, PassageFilter
from litsynth.storage.registry import PaperRegistry, TextInfo

app = typer.Typer(
    name="litsynth",
    help="Search, screen and synthesize the scholarly literature on a research question.",
    no_args_is_help=True,
    add_completion=False,
)
err = Console(stderr=True)

SECTION_KINDS: tuple[str, ...] = tuple(
    kind for kind in get_args(SectionKind) if kind not in ("references", "acknowledgements")
)
STATUS_ORDER = ("accepted", "no_pdf", "ambiguous", "rejected", "shortlisted")


class Exit(IntEnum):
    OK = 0
    CONFIG = 2
    BUDGET = 3
    AUTH = 4
    SCREENING = 5
    SEARCH = 6


def _fail(message: str, code: Exit) -> typer.Exit:
    err.print(f"[bold red]Error:[/] {escape(message)}", highlight=False)
    return typer.Exit(code)


def _parse_cost_cap(value: str | None) -> Decimal | None:
    if value is None:
        return None
    try:
        cap = Decimal(value)
    except InvalidOperation:
        raise typer.BadParameter("must be a number of USD, e.g. 0.50") from None
    if not cap.is_finite() or cap < 0:
        raise typer.BadParameter("must be a number of USD, at least 0")
    return cap


def _settings(cost_cap: Decimal | None) -> Settings:
    try:
        return load_settings(run_cost_cap_usd=cost_cap) if cost_cap is not None else load_settings()
    except ValidationError as error:
        raise _fail(f"invalid settings in .env or the environment:\n{error}", Exit.CONFIG) from None


def _brief(
    question: str | None, brief_file: Path | None, config_dir: Path, options: dict[str, Any]
) -> ResearchBrief:
    """The brief from the question and options, or from a file with the options replacing fields.

    A question on the command line never reads ``brief.yaml``: its subject or domain could
    belong to another topic.
    """
    if question is not None:
        if brief_file is not None:
            raise BriefError("give a question or --brief, not both")
        return build_brief({"question": question, **options}, origin="the command line")
    path = brief_file or config_dir / "brief.yaml"
    if brief_file is None and not path.exists():
        raise BriefError(
            f"no research question: give one on the command line, use --brief, or create {path} "
            "(copy config/brief.example.yaml)"
        )
    return load_brief(path, options)


def _print_brief(brief: ResearchBrief) -> None:
    fields = {
        "Question": brief.question,
        "Subject": brief.subject,
        "Domain": brief.domain,
        "Since": brief.since,
        "Include": "; ".join(brief.inclusion),
        "Exclude": "; ".join(brief.exclusion),
    }
    for name, value in fields.items():
        if value:
            err.print(f"{name}: {value}", highlight=False, markup=False)


def screening_table(result: RunResult) -> Table:
    counts: Counter[str] = Counter(d.status for d in result.state.decisions.values())
    table = Table(title="Screening", title_justify="left")
    table.add_column("Status")
    table.add_column("Papers", justify="right")
    for status in STATUS_ORDER:
        if counts[status]:
            table.add_row(status, str(counts[status]))
    table.add_row("total", str(sum(counts.values())), style="bold")
    return table


def usage_table(usage: UsageReport) -> Table:
    table = Table(title="LLM usage", title_justify="left")
    for column in ("Agent", "Calls", "Input tokens", "Output tokens", "Cost (USD)"):
        table.add_column(column, justify="left" if column == "Agent" else "right")
    rows = [*usage.agents.items(), ("total", usage.total)]
    for name, agent in rows:
        table.add_row(
            name,
            str(agent.calls),
            f"{agent.input_tokens:,}",
            f"{agent.output_tokens:,}",
            f"{agent.cost_usd:.4f}",
            style="bold" if name == "total" else None,
        )
    table.caption = f"Cap ${usage.cap_usd}, remaining ${usage.remaining_usd:.4f}"
    return table


@app.command()
def run(
    question: Annotated[
        str | None,
        typer.Argument(help="The research question. Without it, the brief file is used."),
    ] = None,
    brief_file: Annotated[
        Path | None,
        typer.Option(
            "--brief",
            help="Research brief file (default: brief.yaml in the config directory).",
        ),
    ] = None,
    subject: Annotated[str | None, typer.Option(help="Short name of the subject.")] = None,
    domain: Annotated[
        str | None, typer.Option(help="Application domain, e.g. 'industrial maintenance'.")
    ] = None,
    since: Annotated[
        datetime | None,
        typer.Option(formats=["%Y-%m-%d"], help="Only papers published since this date."),
    ] = None,
    include: Annotated[
        list[str] | None, typer.Option("--include", "-i", help="Inclusion criterion (repeatable).")
    ] = None,
    exclude: Annotated[
        list[str] | None, typer.Option("--exclude", "-x", help="Exclusion criterion (repeatable).")
    ] = None,
    max_results: Annotated[
        int, typer.Option(min=1, help="Most results per source.")
    ] = DEFAULT_MAX_RESULTS,
    max_full_text: Annotated[
        int | None,
        typer.Option(min=0, help="Most full texts to read (default: config/pipeline.yaml)."),
    ] = None,
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh",
            help="Judge again the papers that earlier runs on the same brief already judged.",
        ),
    ] = False,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write the report here, not to stdout.")
    ] = None,
    cost_cap: Annotated[
        str | None,
        typer.Option(
            help="Per-run cost cap in USD (default: LITSYNTH_RUN_COST_CAP_USD).",
            callback=_parse_cost_cap,
        ),
    ] = None,
    config_dir: Annotated[
        Path,
        typer.Option(
            help="Directory with agents.yaml, models.yaml, pipeline.yaml and sources.yaml."
        ),
    ] = Path("config"),
) -> None:
    """Run the full pipeline for QUESTION, or for a brief file, and write a Markdown report.

    With a brief file, the options --subject, --domain, --since, -i and -x replace its fields.
    """
    settings = _settings(cost_cap)  # type: ignore[arg-type]  # converted by _parse_cost_cap
    given = {
        "subject": subject,
        "domain": domain,
        "since": since.date() if since else None,
        "inclusion": include or None,
        "exclusion": exclude or None,
    }
    options = {name: value for name, value in given.items() if value is not None}
    try:
        brief = _brief(question, brief_file, config_dir, options)
    except BriefError as error:
        raise _fail(str(error), Exit.CONFIG) from None
    _print_brief(brief)
    try:
        result = asyncio.run(
            run_pipeline(
                brief,
                settings=settings,
                config_dir=config_dir,
                max_results=max_results,
                max_full_text=max_full_text,
                fresh=fresh,
            )
        )
    except (AgentError, LLMConfigError, RegistryError, SourceConfigError) as error:
        raise _fail(str(error), Exit.CONFIG) from None
    except SearchError as error:
        raise _fail(str(error), Exit.SEARCH) from None
    except LLMAuthenticationError as error:
        raise _fail(str(error), Exit.AUTH) from None
    except ScreeningError as error:
        raise _fail(str(error), Exit.SCREENING) from None

    report = render_markdown(result.state)
    if out is None:
        # Redirected output (`> report.md`) must be UTF-8 whatever the console code page.
        with contextlib.suppress(AttributeError, io.UnsupportedOperation):
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        typer.echo(report, nl=False)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        err.print(f"Report written to {out}", highlight=False)
    for query in result.state.search_queries:
        err.print(f"Query: {query}", highlight=False)
    for note in result.state.search_notes:
        err.print(f"[yellow]Search:[/] {note}", highlight=False)
    if result.state.earlier:
        known = len(result.state.earlier)
        new = len(result.state.papers) - known
        err.print(f"Memory: {known} papers from earlier runs, {new} new", highlight=False)
    for note in result.state.enrich_notes:
        err.print(f"[yellow]Abstracts:[/] {note}", highlight=False)
    routes = Counter(d.route for d in result.state.documents if d.status == "full_text")
    if routes:
        by_route = ", ".join(f"{route} {n}" for route, n in routes.most_common())
        saved = len(result.state.saved_texts & {d.paper_key for d in result.state.documents})
        reused = f", {saved} saved by earlier runs" if saved else ""
        err.print(f"Full text: {routes.total()} papers ({by_route}){reused}", highlight=False)
    for note in result.state.retrieve_notes:
        err.print(f"[yellow]No full text:[/] {note}", highlight=False)
    if result.memory_error is not None:
        err.print(
            f"[yellow]Not saved for later runs:[/] {escape(result.memory_error)}", highlight=False
        )
    err.print(screening_table(result))
    err.print(usage_table(result.usage))
    if result.stopped is not None:
        err.print(f"[bold yellow]Stopped early:[/] {result.stopped.message}", highlight=False)
        raise typer.Exit(Exit.BUDGET)


def texts_table(texts: Sequence[TextInfo]) -> Table:
    """How many texts each route saved, and since when."""
    table = Table(title="Saved full texts", title_justify="left")
    for column in ("Route", "Papers", "Characters", "Oldest"):
        table.add_column(column, justify="right" if column in ("Papers", "Characters") else "left")
    for route in sorted({info.route for info in texts}):
        group = [info for info in texts if info.route == route]
        table.add_row(
            route,
            str(len(group)),
            f"{sum(info.characters for info in group):,}",
            min(info.saved_at for info in group).date().isoformat(),
        )
    return table


@app.command()
def texts(
    route: Annotated[
        str | None,
        typer.Option(help="Only texts from this route, e.g. elsevier_tdm; lists their titles."),
    ] = None,
    delete: Annotated[
        bool, typer.Option("--delete", help="Delete the texts, after asking.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Delete without asking.")] = False,
) -> None:
    """List the full texts saved by earlier runs, or delete them.

    Their passages in the search index are deleted too. The papers and their decisions stay, and
    so do PDFs downloaded from open-access sites, in the fulltext folder of the data directory.
    """
    settings = _settings(None)
    path = settings.registry_path
    if not path.exists():
        typer.echo("No saved full texts.")
        return
    try:
        with PaperRegistry(path) as registry:
            found = registry.list_texts(route)
            if not found:
                typer.echo(
                    f"No saved full texts from {route}." if route else "No saved full texts."
                )
                return
            console = Console()
            console.print(texts_table(found))
            if route is not None:
                for info in found:
                    console.print(f"- {info.title}", highlight=False, markup=False)
            if delete:
                if not yes:
                    typer.confirm(f"Delete these {len(found)} texts?", abort=True)
                if settings.passages_path.exists():
                    LancePassageStore(settings.passages_path).remove([i.paper_id for i in found])
                typer.echo(f"Deleted {registry.delete_texts(route)} texts.")
    except (RegistryError, RetrievalError) as error:
        raise _fail(str(error), Exit.CONFIG) from None


def _print_hit(console: Console, number: int, hit: Hit) -> None:
    paper, passage = hit.paper, hit.passage
    authors = paper.authors[0].name if paper.authors else ""
    if len(paper.authors) > 1:
        authors += " et al."
    byline = ", ".join(str(part) for part in (authors, paper.year) if part)
    where = [passage.section or "", f"page {passage.page}" if passage.page else ""]
    ranks = ", ".join(f"{name} {place}" for name, place in hit.places.items())
    heading = f"{number}. {paper.title}" + (f" ({byline})" if byline else "")
    console.print(heading, style="bold", highlight=False, markup=False)
    where_and_why = " | ".join(part for part in (*where, f"rank by {ranks}") if part)
    console.print(where_and_why, style="dim", highlight=False, markup=False)
    console.print(" ".join(passage.text.split()), highlight=False, markup=False)
    console.print()


@app.command()
def find(
    query: Annotated[str, typer.Argument(help="What to look for, in a few words or a sentence.")],
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="Most passages shown.")] = 5,
    paper: Annotated[
        str | None, typer.Option(help="Only papers with these words in the title.")
    ] = None,
    since: Annotated[int | None, typer.Option(help="Only papers from this year on.")] = None,
    kind: Annotated[
        list[str] | None,
        typer.Option(help=f"Only this kind of section (repeatable): {', '.join(SECTION_KINDS)}."),
    ] = None,
    config_dir: Annotated[Path, typer.Option(help="Directory with retrieval.yaml.")] = Path(
        "config"
    ),
) -> None:
    """Find passages about QUERY in the saved full texts.

    Combines a search by meaning, by keywords and by metadata. It runs on this computer, without
    an LLM. New texts are indexed first; the embedding model is downloaded the first time.
    """
    if kind and (unknown := sorted(set(kind) - set(SECTION_KINDS))):
        raise typer.BadParameter(f"unknown kind of section: {', '.join(unknown)}")
    settings = _settings(None)
    if not settings.registry_path.exists():
        typer.echo("No saved full texts.")
        return
    try:
        config = RetrievalConfig.load(config_dir / "retrieval.yaml")
        embedder = SentenceTransformerEmbedder(config.embedding)
        with PaperRegistry(settings.registry_path) as registry:
            texts = registry.list_texts()
            wanted = paper.casefold() if paper else ""
            papers = {info.paper_id for info in texts if wanted in info.title.casefold()}
            if not papers:
                typer.echo("No saved full texts" + (" with this title." if texts else "."))
                return
            store = LancePassageStore(
                settings.passages_path,
                signature=signature(config, embedder),
                hnsw_above=config.search.hnsw_above,
            )
            index = PassageIndex(registry, store, embedder, config)
            index.sync(
                lambda number, total, title: err.print(
                    f"Indexing {number}/{total}: {title}", highlight=False, markup=False
                )
            )
            only = PassageFilter(
                paper_ids=papers if paper else None,
                since_year=since,
                kinds=cast(list[SectionKind], kind) if kind else None,
            )
            hits = index.search(query, limit=limit, only=only)
    except (RegistryError, RetrievalError) as error:
        raise _fail(str(error), Exit.CONFIG) from None
    if not hits:
        typer.echo("No passage found.")
    console = Console()
    for number, hit in enumerate(hits, start=1):
        _print_hit(console, number, hit)


@app.command()
def agents(
    config_dir: Annotated[
        Path, typer.Option(help="Directory with agents.yaml and pipeline.yaml.")
    ] = Path("config"),
) -> None:
    """List the enabled agents and the agent configured for each pipeline stage."""
    try:
        registry = AgentRegistry.from_config(config_dir / "agents.yaml")
        pipeline = PipelineConfig.load(config_dir / "pipeline.yaml")
    except AgentError as error:
        raise _fail(str(error), Exit.CONFIG) from None
    stage_of: dict[str, list[str]] = {}
    for stage in pipeline.stages:
        for name in pipeline.agent_names(stage):
            stage_of.setdefault(name, []).append(stage)

    table = Table(title="Agents", title_justify="left")
    for column in ("Agent", "Stages", "LLM", "Description"):
        table.add_column(column)
    for name in registry.names():
        agent_cls = registry.get(name)
        table.add_row(
            name,
            ", ".join(stage_of.get(name, [])) or "-",
            "yes" if agent_cls.needs_llm else "no",
            agent_cls.description,
        )
    Console().print(table)
    missing = sorted(set(stage_of) - set(registry.names()))
    if missing:
        raise _fail(f"pipeline.yaml names agents that are not enabled: {missing}", Exit.CONFIG)
