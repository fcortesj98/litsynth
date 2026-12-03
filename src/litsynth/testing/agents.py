"""A minimal reference agent, used in tests and as a template for new agents."""

from pydantic import BaseModel, ConfigDict, Field

from litsynth.agents.base import BaseAgent


class EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    times: int = Field(default=1, ge=1, le=10)


class EchoOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str


class EchoAgent(BaseAgent[EchoInput, EchoOutput]):
    """Repeats its input. Deterministic: needs no LLM."""

    name = "echo"
    description = "Repeats the input text; reference agent for tests and templates."

    async def run(self, data: EchoInput) -> EchoOutput:
        return EchoOutput(text=" ".join([data.text] * data.times))
