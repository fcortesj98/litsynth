"""Wire the pipeline nodes into a LangGraph graph.

``search → dedupe → recall → prefilter → enrich → screen_abstract → retrieve → index →
screen_full → extract → synthesize → verify``. After every node, a run that was stopped (budget)
goes to ``END``.
"""

from itertools import pairwise
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from litsynth.agents.base import Agent
from litsynth.agents.pipeline import ScreeningSettings
from litsynth.agents.stages import StageName
from litsynth.graph.nodes import PipelineNodes
from litsynth.graph.state import RunState
from litsynth.retrieval.excerpts import ExcerptMaker
from litsynth.storage.memory import BriefMemory

NODE_ORDER = (
    "search",
    "dedupe",
    "recall",
    "prefilter",
    "enrich",
    "screen_abstract",
    "retrieve",
    "index",
    "screen_full",
    "extract",
    "synthesize",
    "verify",
)


def _next_or_end(next_node: str) -> Any:
    def route(state: RunState) -> str:
        return END if state.stopped is not None else next_node

    return route


def build_graph(
    agents: dict[StageName, Agent],
    screening: ScreeningSettings,
    memory: BriefMemory | None = None,
    excerpts: ExcerptMaker | None = None,
) -> CompiledStateGraph[RunState, None, RunState, RunState]:
    """Compile the pipeline graph for one run's agents.

    Without ``memory``, every paper is new. Without ``excerpts``, the full-text pass reads the
    beginning and the end of each text.
    """
    graph = StateGraph(RunState)
    for name, node in PipelineNodes(agents, screening, memory, excerpts).all().items():
        graph.add_node(name, node)
    graph.add_edge(START, NODE_ORDER[0])
    for current, following in pairwise(NODE_ORDER):
        graph.add_conditional_edges(current, _next_or_end(following), [following, END])
    graph.add_edge(NODE_ORDER[-1], END)
    return graph.compile()
