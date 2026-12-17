"""`LlmScreen`: one model call scores a batch of documents, following the screening method.

The graph hands it one batch at a time, on abstracts or on full text, and derives every status
from its judgements in plain Python (`litsynth.screening.rules`). An unusable answer gets one
repair request showing the model what was wrong; a second unusable answer fails the batch,
since a partial batch is never accepted.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage

from litsynth.agents.base import BaseAgent
from litsynth.agents.llm_screen.parse import parse_batch
from litsynth.agents.llm_screen.prompt import SYSTEM_PROMPT, label, user_message
from litsynth.agents.stages import ScreenInput, ScreenOutput
from litsynth.core.errors import ScreeningError
from litsynth.llm.prompts import build_messages
from litsynth.screening.models import ScreeningJudgement

logger = logging.getLogger(__name__)

#: Longest error shown to the model in a repair request.
MAX_REPAIR_ERROR_CHARS = 800
MAX_KEYS_IN_ERROR = 3


def repair_request(error: ValueError, labels: list[str]) -> str:
    """What the model is told when its answer could not be used."""
    return (
        f"Your answer could not be used: {str(error)[:MAX_REPAIR_ERROR_CHARS]}\n"
        f"Answer again with JSON only, with exactly one decision for each of "
        f"{', '.join(labels)}, using these labels as keys."
    )


class LlmScreen(BaseAgent[ScreenInput, ScreenOutput]):
    name = "llm_screen"
    description = "An LLM scores each batch 0-5 with conditions, following the screening method."
    needs_llm = True

    async def run(self, data: ScreenInput) -> ScreenOutput:
        labels = [label(i) for i in range(len(data.items))]
        keys = {lab: item.paper.key for lab, item in zip(labels, data.items, strict=True)}
        messages = build_messages(SYSTEM_PROMPT, user_message(data.brief, data.stage, data.items))
        reply = await self.llm.ainvoke(messages)
        try:
            judgements = parse_batch(reply.text, labels)
        except ValueError as error:
            logger.warning("%s: unusable answer, asking again: %s", self.name, error)
            messages = [
                *messages,
                AIMessage(reply.text),
                HumanMessage(repair_request(error, labels)),
            ]
            reply = await self.llm.ainvoke(messages)
            try:
                judgements = parse_batch(reply.text, labels)
            except ValueError as second:
                raise ScreeningError(self._failure(data, second)) from second
        return ScreenOutput(judgements=tuple(self._with_key(j, keys) for j in judgements))

    @staticmethod
    def _with_key(judgement: ScreeningJudgement, keys: dict[str, str]) -> ScreeningJudgement:
        return judgement.model_copy(update={"key": keys[judgement.key]})

    def _failure(self, data: ScreenInput, error: ValueError) -> str:
        papers = [item.paper.key for item in data.items]
        shown = ", ".join(papers[:MAX_KEYS_IN_ERROR])
        more = (
            f" and {len(papers) - MAX_KEYS_IN_ERROR} more"
            if len(papers) > MAX_KEYS_IN_ERROR
            else ""
        )
        return (
            f"{self.name}: the model's answer for a batch of {len(papers)} documents "
            f"({data.stage} pass) could not be used, even after asking again ({error}). "
            f"Papers: {shown}{more}. Run again, or set another model for {self.name} in "
            "config/models.yaml."
        )
