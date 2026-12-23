"""Exception hierarchy for litsynth.

Every error raised on purpose by litsynth derives from `LitsynthError`, so callers can catch
the whole family at once.
"""

from decimal import Decimal


class LitsynthError(Exception):
    """Base class for all litsynth errors."""


class InvalidIdentifierError(LitsynthError, ValueError):
    """A scholarly identifier (DOI, arXiv ID, ...) could not be parsed.

    Subclasses `ValueError` so Pydantic validators report it as a validation error.
    """

    def __init__(self, id_type: str, value: str) -> None:
        self.id_type = id_type
        self.value = value
        super().__init__(f"invalid {id_type} identifier: {value!r}")


class IdentifierConflictError(LitsynthError):
    """Two records carry different values for the same identifier type."""

    def __init__(self, id_type: str, left: str, right: str) -> None:
        self.id_type = id_type
        self.left = left
        self.right = right
        super().__init__(f"conflicting {id_type} identifiers: {left!r} vs {right!r}")


class RegistryError(LitsynthError):
    """The paper registry could not complete an operation."""


class AgentError(LitsynthError):
    """Base class for agent framework errors."""


class AgentRegistrationError(AgentError):
    """An agent class is invalid, unknown, or clashes with another registered agent."""


class AgentDependencyError(AgentError):
    """An agent was built or run without a dependency it needs (e.g. an LLM)."""


class AgentInputError(AgentError):
    """Input passed to an agent does not match its ``input_model``."""


class AgentOutputError(AgentError):
    """An agent returned something other than its ``output_model``."""


class LLMError(LitsynthError):
    """Base class for LLM backend errors."""


class LLMConfigError(LLMError):
    """The model configuration is incomplete or invalid."""


class LLMAuthenticationError(LLMError):
    """The LLM endpoint rejected the credentials (expired, revoked or not allowed)."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(
            "The LLM endpoint rejected the request as unauthorized. The API key may be "
            "expired, revoked or not allowed to use this model: check or renew LLM_API_KEY. "
            f"({detail})"
        )


class BudgetExceededError(LLMError):
    """The per-run cost cap was reached; the run stops before the next hosted LLM call."""

    def __init__(self, cap_usd: Decimal, spent_usd: Decimal, agent: str) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = spent_usd
        self.agent = agent
        super().__init__(
            f"Per-run cost cap of ${cap_usd} reached (${spent_usd:.6f} spent): agent {agent!r} "
            "was stopped before its next LLM call. Results so far are kept. Raise "
            "LITSYNTH_RUN_COST_CAP_USD or switch the agent to a local Ollama model to continue."
        )


class ScreeningError(LitsynthError):
    """Base class for screening errors."""


class ScreeningCoverageError(ScreeningError):
    """A screening batch did not return exactly one judgement per submitted paper."""

    def __init__(self, missing: list[str], unexpected: list[str], duplicated: list[str]) -> None:
        self.missing = missing
        self.unexpected = unexpected
        self.duplicated = duplicated
        problems = [
            f"{label}: {', '.join(keys)}"
            for label, keys in (
                ("missing", missing),
                ("unexpected", unexpected),
                ("duplicated", duplicated),
            )
            if keys
        ]
        super().__init__(
            "screening batch must return exactly one judgement per paper; " + "; ".join(problems)
        )


class BriefError(LitsynthError):
    """The research brief file is missing, unreadable or invalid."""


class GoldenSetError(LitsynthError):
    """A golden set is invalid, unlabelled, or could not be evaluated."""


class PipelineConfigError(AgentError):
    """``config/pipeline.yaml`` is invalid, or names an agent that cannot serve its stage."""


class SourceError(LitsynthError):
    """A scholarly source could not answer a query (network, HTTP or parse failure)."""

    def __init__(self, source: str, detail: str) -> None:
        self.source = source
        self.detail = detail
        super().__init__(f"source {source!r} failed: {detail}")


class SourceConfigError(LitsynthError):
    """``config/sources.yaml`` is invalid."""


class SearchError(LitsynthError):
    """No source could be searched: every enabled source failed or was skipped."""


class RetrievalError(LitsynthError):
    """The passage index could not be configured, built or searched."""
