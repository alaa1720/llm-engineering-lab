# Bounded Tool-Using Agents

The agent helper is a small orchestration primitive, not a complete autonomous agent framework.

## Guardrails in this implementation

- Tools are selected from an explicit allowlist.
- The caller supplies a strict maximum tool-call budget.
- Each tool receives structured arguments.
- Unknown tools fail closed.
- The model/provider decision function is injected, so the loop is testable without an external API.

## Production requirements

- Validate tool arguments against schemas.
- Apply per-tool authorization and tenant scoping.
- Set timeouts and resource budgets for every tool.
- Require human approval for consequential actions.
- Log tool name, duration, outcome, and correlation ID without leaking secrets.
- Treat tool output as untrusted input and defend against prompt injection.
- Make retries idempotent and avoid retrying irreversible actions blindly.

## Key principle

A model suggestion is not authorization. The application, not the model, decides which tools are available and what the caller is allowed to do.
