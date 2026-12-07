import pytest

from llm_lab.agents import AgentDecision, ToolCall, run_tool_loop


def test_agent_executes_only_registered_tools():
    decisions = iter(
        [
            AgentDecision(tool_call=ToolCall("add", {"a": "2", "b": "3"})),
            AgentDecision(final_answer="5"),
        ]
    )
    result = run_tool_loop(
        lambda _: next(decisions),
        {"add": lambda args: str(int(args["a"]) + int(args["b"]))},
    )
    assert result == "5"


def test_agent_rejects_unknown_tools():
    with pytest.raises(ValueError, match="not allowlisted"):
        run_tool_loop(
            lambda _: AgentDecision(tool_call=ToolCall("shell", {})),
            {},
        )


def test_agent_enforces_tool_budget():
    with pytest.raises(RuntimeError, match="tool budget"):
        run_tool_loop(
            lambda _: AgentDecision(tool_call=ToolCall("noop", {})),
            {"noop": lambda _: "ok"},
            max_steps=1,
        )
