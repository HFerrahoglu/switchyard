# switchyard

An OpenAI-compatible gateway that sends each chat request to the cheapest model that can handle it, falls back to another provider when one fails, and keeps track of what you spend.

Point any OpenAI client (the `openai` SDK, OpenCode, Cline, ...) at it and use `"model": "auto"`.

## Features

- **Tiered routing**: rules on prompt size, tool use and keywords pick a tier (`fast`, `strong`, ...). Clients can also ask for a tier by name.
- **Fallback**: each tier is an ordered list of targets. Connection errors, timeouts, 429s and 5xx move on to the next one; 4xx errors are returned as-is.
- **Any OpenAI-compatible upstream**: OpenRouter, a self-hosted vLLM server, Ollama. Per-target `extra` fields are merged into the request body, e.g. OpenRouter provider preferences.
- **Streaming**: SSE is relayed untouched, and token usage is read from the final chunk.
- **Cache**: identical non-streaming requests are answered from SQLite.
- **Spend tracking**: per-request cost from configured prices, a daily budget and a `/stats` endpoint.

## Quick start

```bash
uv sync
cp config.example.yaml config.yaml
export OPENROUTER_API_KEY=sk-or-...
uv run switchyard -c config.yaml
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hi"}]}'
```

Response headers show what happened: `x-switchyard-tier`, `x-switchyard-model` and `x-switchyard-cache`.

Set `SWITCHYARD_API_KEY` to require `Authorization: Bearer <key>` on requests. Send `x-switchyard-cache: bypass` to skip the cache for one request.

## Configuration

See [`config.example.yaml`](config.example.yaml). Rules are checked in order and the first match wins; if none match, the default tier is used.

| Rule field | Matches when |
|---|---|
| `min_tokens` | the estimated prompt size is at least this many tokens |
| `has_tools` | the request does (or does not) include `tools` |
| `keywords` | the last user message contains any of the words |

## Endpoints

| Method | Path | |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI chat completions, streaming or not |
| GET | `/v1/models` | `auto` plus the configured tiers |
| GET | `/stats` | today's spend, broken down by model |
| GET | `/healthz` | liveness check |

## Development

```bash
uv run pytest
```

## Roadmap

- [ ] Benchmark: routing savings compared with always using the strong tier
- [ ] Benchmark: the same model served by fp4 and fp8 providers on OpenRouter
- [ ] Self-hosted vLLM upstream on RunPod
- [ ] LLM-based difficulty classifier
