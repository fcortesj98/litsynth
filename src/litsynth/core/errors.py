"""Exception hierarchy for litsynth.

Every error raised on purpose by litsynth derives from `LitsynthError`, so callers can catch
the whole family at once.
"""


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
