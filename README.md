# switchyard

An OpenAI-compatible gateway that sends each chat request to the cheapest model that can handle it, falls back to another provider when one fails, and keeps track of what you spend.

Point any OpenAI client (the `openai` SDK, OpenCode, Cline, ...) at it and use `"model": "auto"`.

## Features

- **Tiered routing**: rules on prompt size, tool use and keywords pick a tier (`fast`, `strong`, ...). Clients can also ask for a tier by name.
- **Fallback**: each tier is an ordered list of targets. Connection errors, timeouts, rejected upstream keys, 429s and 5xx move on to the next one; other 4xx errors mean the request itself is wrong and are returned as-is.
- **Any OpenAI-compatible upstream**: OpenRouter, a self-hosted vLLM server, Ollama. Per-target `extra` fields are merged into the request body, e.g. OpenRouter provider preferences.
- **Streaming**: SSE is relayed untouched, and token usage is read from the final chunk.
- **Cache**: identical non-streaming requests with `temperature: 0` are answered from SQLite. Sampled requests are never cached unless the client asks for it.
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

Set `SWITCHYARD_API_KEY` to require `Authorization: Bearer <key>` on requests. Send `x-switchyard-cache: force` to cache a request regardless of temperature, or `x-switchyard-cache: bypass` to skip the cache.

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

## Benchmark: does fp4 hurt quality?

OpenRouter serves the same open-weight model from many providers at different precisions, and the fp4 endpoints are usually the cheapest. To see what that costs in quality, I ran DeepSeek V4.1 Flash (1017) on all 1,319 GSM8K test problems and the 311 MATH-500 problems with integer answers: once through fp8-only providers and once through fp4-only providers, using OpenRouter's `provider.quantizations` filter.

|  | fp8 | fp4 |
|---|---|---|
| Accuracy, all 1,630 problems | 96.6% (95.6–97.4) | 96.4% (95.4–97.2) |
| GSM8K | 97.3% | 97.0% |
| MATH-500, integer answers | 93.9% | 93.6% |
| Median latency | 1.3 s | 1.1 s |
| Cost of the run | $0.250 | $0.195 |

95% Wilson intervals in brackets. Run on 12 Dec 2026, temperature 0.6, the model's default non-reasoning mode, one sample per problem.

- **No measurable quality difference.** On the same problems, 8 were solved only through fp8 and 4 only through fp4 (exact McNemar p = 0.39).
- **fp4 was 22% cheaper** and had a lower median latency.
- **Limits:** one model, math problems with short answers, reasoning off. OpenRouter spread the requests over 7 fp4 and 12 fp8 providers, so this compares the two pools, not individual providers. Long reasoning chains, code or long contexts may behave differently.

Full report with the per-provider breakdown: [`bench/results/20261212-023706-quant.md`](bench/results/20261212-023706-quant.md). Raw per-request results are in the matching `.jsonl`.

### With reasoning enabled

I repeated the comparison on the 311 MATH-500 problems with `reasoning: {effort: "high"}`.

|  | fp8 | fp4 |
|---|---|---|
| Accuracy | 94.2% (91.0–96.3) | 93.9% (90.7–96.1) |
| Median reasoning tokens | 165 | 215 |
| Cost of the run | $0.087 | $0.070 |

Again no difference: one problem was solved only through fp8 and none only through fp4. The catch is that the model kept its reasoning short even at high effort, and accuracy matched the non-reasoning run, so this still does not test long reasoning chains. Report: [`bench/results/20261212-025041-quant.md`](bench/results/20261212-025041-quant.md).

```bash
uv run python bench/quant.py --gsm8k 1319 --math 311 --concurrency 16
uv run python bench/quant.py --gsm8k 0 --math 311 --reasoning high --max-tokens 16384 --concurrency 16
```

The script reads `OPENROUTER_API_KEY` from the environment or a `.env` file.

## Development

```bash
uv run pytest
```

## Roadmap

- [x] Benchmark: the same model served by fp4 and fp8 providers on OpenRouter
- [ ] Repeat the fp4 / fp8 comparison on coding tasks and on problems that need long reasoning
- [ ] Benchmark: routing savings compared with always using the strong tier
- [ ] Self-hosted vLLM upstream on RunPod
- [ ] LLM-based difficulty classifier
