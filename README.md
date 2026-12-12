# switchyard

An OpenAI-compatible gateway that sends each chat request to the cheapest model that can handle it, falls back to another provider when one fails, and keeps track of what you spend.

Point any OpenAI client (the `openai` SDK, OpenCode, Cline, ...) at it and use `"model": "auto"`.

## Features

- **Tiered routing**: rules on prompt size, tool use and keywords pick a tier (`fast`, `strong`, ...). Requests no rule matches can be labelled easy or hard by a cheap classifier model. Clients can also ask for a tier by name.
- **Fallback**: each tier is an ordered list of targets. Connection errors, timeouts, rejected upstream keys, 429s and 5xx move on to the next one; other 4xx errors mean the request itself is wrong and are returned as-is.
- **Any OpenAI-compatible upstream**: OpenRouter, a self-hosted vLLM server, Ollama. Per-target `extra` fields are merged into the request body, e.g. OpenRouter provider preferences.
- **Streaming**: SSE is relayed untouched, and token usage is read from the final chunk.
- **Cache**: identical non-streaming requests with `temperature: 0` are answered from SQLite. Sampled requests are never cached unless the client asks for it.
- **Spend and quality tracking**: per-request cost from configured prices, a daily budget, and a `/stats` endpoint that also reports which provider served each model and how often responses were cut off at the token limit (`finish_reason: length`).

## Quick start

```bash
uv sync
cp config.example.yaml config.yaml
echo "OPENROUTER_API_KEY=sk-or-..." > .env   # or export it
uv run switchyard -c config.yaml
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hi"}]}'
```

Response headers show what happened: `x-switchyard-tier`, `x-switchyard-route` (`explicit`, `rule`, `classifier` or `default`), `x-switchyard-model` and `x-switchyard-cache`.

Set `SWITCHYARD_API_KEY` to require `Authorization: Bearer <key>` on requests. Send `x-switchyard-cache: force` to cache a request regardless of temperature, or `x-switchyard-cache: bypass` to skip the cache.

## Configuration

See [`config.example.yaml`](config.example.yaml). Rules are checked in order and the first match wins. If none match and a `classifier` is configured, the gateway asks that model whether the last user message is easy or hard and routes hard ones to its `hard_tier`; otherwise, or if the classifier fails, the default tier is used.

With reasoning turned off, DeepSeek V4.1 Flash answers the classifier prompt with a single token in about half a second, for roughly $0.00001 per request. Classifier calls are logged and appear in `/stats` like any other model.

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
| GET | `/stats` | today's spend and truncation counts by tier and model (classifier calls included), and by serving provider |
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

### Harder tests: long reasoning, code and long context

Short math answers may simply be too easy to show a difference, so I added three tasks where precision loss is more likely to hurt:

| Task | n per arm | fp8 | fp4 | fp4 − fp8, paired |
|---|---|---|---|---|
| AIME 2024 + 2025, reasoning effort high, 2 samples | 120 | 99.2% | 97.5% | −1.7 pp (95% CI −4.2 to 0.0), McNemar p = 0.50 |
| HumanEval+, 2 samples | 328 | 90.9% | 92.7% | +1.8 pp (−0.6 to +4.3), p = 0.21 |
| Key/value retrieval in 128k-token prompts | 360 | 90.0% | 86.4% | −3.6 pp (−14.2 to +6.7), p = 0.05 |

- **HumanEval+** runs each answer against the original tests and then against every HumanEval+ input (about 1,000 per problem), comparing outputs with the reference solution.
- **Key/value retrieval** hides 12 keys in about 12,800 random `key: value` records. Each asked key has 5 decoys that differ from it by one character. All 30 prompts are generated from a fixed seed, so both arms see the same ones.
- **Paired intervals** come from a bootstrap over problems (over prompts for retrieval), so repeated samples and the 12 keys of one prompt are not counted as independent evidence. McNemar does count them separately, which is why its p-value for retrieval looks much stronger than the interval.

What this shows:

- **No consistent quality difference.** The sign flips between tasks and no interval excludes zero.
- **Failures were almost all truncation, not wrong answers.** Every AIME miss hit the 32k-token limit before answering. In the retrieval task, every failed key but one came from responses cut off at 8,192 tokens while the model was still reasoning; the exception was a single wrong value. Truncation happened 7 times through fp4 and 4 times through fp8 across these two tasks: a hint worth checking, too few to call.
- **Providers differ more than precisions.** On the same retrieval task, accuracy was 50% and 71% through StepFun and DeepInfra but 100% through Morph, InferenceNet and Doubleword, all of them fp8. The model wrote about 1,600 to 4,900 tokens on average depending on the provider. Routing gave providers different prompts, so this still needs a pinned-provider run.
- **Caveats.** AIME 2024 and 2025 are near the ceiling for this model and are likely in its training data. While building these tasks I found and fixed two grading bugs (an AIME answer stored as `336^\circ`, and HumanEval tests that call helper functions defined in the prompt). I discarded a first retrieval run because its 2,048-token cap truncated most answers.

Reports: [AIME](bench/results/20261212-032231-aime.md), [HumanEval+](bench/results/20261212-032038-code.md), [retrieval](bench/results/20261212-032653-longctx.md). These three runs cost $1.32 in total.

### Pinning individual providers

Since the provider seemed to matter more than the precision, I pinned six providers with `provider.only` and sent each the same 20 retrieval prompts (128k tokens, 12 keys with 5 decoys each). I also tried DeepSeek's own endpoint as a reference, but my account's data policy blocks it, since that endpoint may keep prompts.

| Provider | Precision | Accuracy | Prompts truncated (of 20) | Wrong values |
|---|---|---|---|---|
| Pearl Research | fp4 | 95.0% | 1 | 0 |
| InferenceNet | fp8 | 93.3% | 1 | 4 |
| StepFun | fp8 | 90.0% | 2 | 0 |
| DeepInfra | fp8 | 89.0% | 2 | 0 |
| Relace | fp4 | 79.2% | 4 | 2 |
| Morph | fp8 | 75.0% | 5 | 0 |

Accuracy is over 240 keys per provider (228 for DeepInfra, which failed one prompt with a provider error).

- **Precision does not predict quality here.** The two fp4 providers came first and fifth.
- **Truncation again explains most of the spread,** and it clusters on a few prompts: one prompt hit the 8,192-token limit on 4 of the 6 providers, another on 3. Part of it is how hard the model finds a prompt, with provider-to-provider variation on top.
- **Every wrong value belonged to a decoy key** one character away from the asked key: 4 through InferenceNet, 2 through Relace. These are real retrieval errors, but too few to compare providers.
- **20 prompts cannot rank providers.** Bootstrap intervals over prompts are about ±15–25 points. Per-key McNemar tests report p < 0.01 for some pairs only because they treat the 12 keys of one prompt as independent.

For a gateway the practical lesson is to measure the specific providers you pin, give reasoning models a generous token budget, and track `finish_reason: length` as its own failure mode. Report: [`bench/results/20261212-035229-longctx.md`](bench/results/20261212-035229-longctx.md). This run cost $1.07.

```bash
uv run python -m bench.quant --task math --gsm8k 1319 --math 311 --concurrency 16
uv run python -m bench.quant --task math --gsm8k 0 --math 311 --reasoning high --max-tokens 16384 --concurrency 16
uv run python -m bench.quant --task aime --samples 2 --reasoning high --max-tokens 32000 --timeout 1500 --concurrency 24
uv run python -m bench.quant --task code --samples 2 --max-tokens 4096 --concurrency 16
uv run python -m bench.quant --task longctx --context 128000 --prompts 30 --keys 12 --decoys 5 --seed 1 \
    --temperature 0 --max-tokens 8192 --concurrency 8
```

The script reads `OPENROUTER_API_KEY` from the environment or a `.env` file. Use `--arms deepinfra/fp8 relace/fp4` to compare individual providers instead of quantization pools, and `--max-cost` to cap spending. The code task runs model-written code locally in a subprocess with a timeout; run it in a container if that worries you.

## Development

```bash
uv run pytest
```

## Roadmap

- [x] Benchmark: the same model served by fp4 and fp8 providers on OpenRouter
- [x] Repeat the fp4 / fp8 comparison on coding, long reasoning and long context
- [x] Pin individual providers on the same problems
- [x] Record `finish_reason` in the gateway and show truncation rates per model and provider in `/stats`
- [ ] Rerun the reasoning-heavy tasks with larger token budgets and more prompts per provider
- [ ] Self-hosted vLLM upstream on RunPod
- [x] LLM-based difficulty classifier
- [ ] Benchmark: routing savings and quality with the classifier against always using the strong tier
