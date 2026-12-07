"""A bounded tool-execution loop independent of any model SDK."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AgentDecision:
    final_answer: str | None = None
    tool_call: ToolCall | None = None


@dataclass(frozen=True, slots=True)
class ToolObservation:
    name: str
    output: str


def run_tool_loop(
    decide: Callable[[list[ToolObservation]], AgentDecision],
    tools: Mapping[str, Callable[[Mapping[str, str]], str]],
    max_steps: int = 4,
) -> str:
    """Execute only registered tools and stop after a strict number of actions."""
    if max_steps < 0:
        raise ValueError("max_steps cannot be negative")
    observations: list[ToolObservation] = []
    for _ in range(max_steps + 1):
        decision = decide(observations)
        if decision.final_answer is not None:
            return decision.final_answer
        if decision.tool_call is None:
            raise ValueError("Agent decision must contain a final answer or a tool call")
        tool = tools.get(decision.tool_call.name)
        if tool is None:
            raise ValueError(f"Tool is not allowlisted: {decision.tool_call.name}")
        if len(observations) == max_steps:
            break
        output = tool(decision.tool_call.arguments)
        observations.append(ToolObservation(decision.tool_call.name, str(output)))
    raise RuntimeError(f"Agent exceeded its tool budget ({max_steps})")
