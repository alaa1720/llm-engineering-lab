# Provider Integration

The OpenAI adapter is optional and isolated in `llm_lab.providers.OpenAIProvider`.

## Install and configure

```bash
python -m pip install -e ".[openai,dev]"
export OPENAI_API_KEY="..."
export OPENAI_MODEL="your-enabled-generation-model"
export OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
```

Do not put a real key in source control, test fixtures, shell history, screenshots, or logs. Use a secret manager for deployed workloads.

## API boundaries

- Text generation uses the OpenAI Responses API.
- Semantic retrieval uses the Embeddings API.
- The adapter returns text, model identity, and token usage metadata.
- The SDK client can be injected so tests run offline and do not require credentials.
- Generation requests set `store=False`; review the provider's current data controls and your organization's requirements before sending sensitive content.

## Failure handling

The adapter intentionally does not hide SDK exceptions. Applications should add explicit timeouts, bounded retries for transient failures, rate-limit handling, request correlation, and usage/cost monitoring at the application boundary. Avoid retrying non-idempotent tools just because a model request timed out.

## Model selection

Model names are configuration, not hard-coded assumptions. Choose a model enabled for your API project, measure quality and latency on your evaluation set, and re-check pricing and availability before deployment.
