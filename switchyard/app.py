from __future__ import annotations

import hmac
import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .config import Config, Target
from .router import last_user_text, route
from .store import Store

FALLTHROUGH = {401, 403, 408, 409, 425, 429, 500, 502, 503, 504}
CLASSIFY_PROMPT = (
    "Decide whether answering the user request well needs a strong model. "
    "Reply with exactly one word: easy or hard. "
    "hard: multi-step reasoning, non-trivial code, math, careful analysis. "
    "easy: chit-chat, simple facts, short rewrites, formatting."
)


def authorized(header: str, api_key: str) -> bool:
    return hmac.compare_digest(header.encode(), f"Bearer {api_key}".encode())


def merge(seen: dict, chunk: dict) -> dict:
    """Fold a completion or a streamed chunk into what we log: usage, finish reason and serving provider."""
    seen["usage"] = chunk.get("usage") or seen.get("usage")
    seen["provider"] = chunk.get("provider") or seen.get("provider")
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            seen["finish_reason"] = choice["finish_reason"]
    return seen


def meta(tier: str, how: str, model: str, cache: str = "miss") -> dict:
    return {
        "x-switchyard-tier": tier,
        "x-switchyard-route": how,
        "x-switchyard-model": model,
        "x-switchyard-cache": cache,
    }


def create_app(cfg: Config, client: httpx.AsyncClient | None = None) -> FastAPI:
    store = Store(cfg.db_path)
    http = client or httpx.AsyncClient()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await http.aclose()

    app = FastAPI(title="switchyard", lifespan=lifespan)

    def prepare(target: Target, body: dict) -> httpx.Request:
        up = cfg.upstreams[target.upstream]
        payload = {**body, **target.extra, "model": target.model}
        if payload.get("stream"):
            payload["stream_options"] = {**payload.get("stream_options", {}), "include_usage": True}
        headers = {"Authorization": f"Bearer {up.api_key}"} if up.api_key else {}
        url = f"{up.base_url}/chat/completions"
        return http.build_request("POST", url, json=payload, headers=headers, timeout=up.timeout)

    def record(tier: str, target: Target, status: int, started: float, outcome: dict | None = None) -> None:
        outcome = outcome or {}
        usage = outcome.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        store.log(
            ts=time.time(), tier=tier, upstream=target.upstream, model=target.model,
            provider=outcome.get("provider"), finish_reason=outcome.get("finish_reason"),
            prompt_tokens=prompt, completion_tokens=completion, cost=target.cost(prompt, completion),
            latency_ms=int((time.perf_counter() - started) * 1000), status=status, cached=0,
        )

    async def first_available(tier: str, body: dict) -> tuple[Target, httpx.Response, float]:
        errors = []
        for target in cfg.tiers[tier]:
            started = time.perf_counter()
            try:
                response = await http.send(prepare(target, body), stream=True)
            except httpx.HTTPError as exc:
                errors.append(f"{target.model}: {type(exc).__name__}")
                record(tier, target, 0, started)
                continue
            if response.status_code in FALLTHROUGH:
                await response.aclose()
                errors.append(f"{target.model}: HTTP {response.status_code}")
                record(tier, target, response.status_code, started)
                continue
            return target, response, started
        raise HTTPException(502, detail={"error": "all upstreams failed", "attempts": errors})

    async def classify(body: dict) -> str:
        classifier = cfg.classifier
        request = {
            "messages": [
                {"role": "system", "content": CLASSIFY_PROMPT},
                {"role": "user", "content": last_user_text(body)[:4000]},
            ],
            "temperature": 0,
            "max_tokens": 5,
        }
        started = time.perf_counter()
        try:
            response = await http.send(prepare(classifier.target, request))
            data = response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            record("classifier", classifier.target, 0, started)
            return cfg.default_tier
        record("classifier", classifier.target, response.status_code, started, merge({}, data))
        answer = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return classifier.hard_tier if answer.strip().lower().startswith("hard") else cfg.default_tier

    async def relay(response: httpx.Response, tier: str, target: Target, started: float):
        seen: dict = {}
        try:
            async for line in response.aiter_lines():
                if line.startswith("data: {"):
                    try:
                        merge(seen, json.loads(line[6:]))
                    except json.JSONDecodeError:
                        pass
                yield line + "\n"
        finally:
            await response.aclose()
            record(tier, target, response.status_code, started, seen)

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        names = ["auto", *cfg.tiers]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "switchyard"} for n in names]}

    @app.get("/stats")
    async def stats():
        return {
            "spent_today": round(store.spent_today(), 6),
            "daily_budget": cfg.daily_budget,
            "models": store.stats(),
            "providers": store.provider_stats(),
        }

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if cfg.api_key and not authorized(request.headers.get("authorization", ""), cfg.api_key):
            raise HTTPException(401, "invalid api key")
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "body must be JSON") from None
        try:
            tier, how = route(cfg, body)
        except KeyError:
            raise HTTPException(404, f"unknown model {body.get('model')!r}, use 'auto' or one of {sorted(cfg.tiers)}") from None
        if cfg.daily_budget is not None and store.spent_today() >= cfg.daily_budget:
            raise HTTPException(429, "daily budget exhausted")
        if tier is None and cfg.classifier:
            tier, how = await classify(body), "classifier"
        tier = tier or cfg.default_tier

        stream = bool(body.get("stream"))
        cache_mode = request.headers.get("x-switchyard-cache")
        deterministic = body.get("temperature") == 0 or cache_mode == "force"
        cacheable = not stream and cfg.cache_ttl > 0 and deterministic and cache_mode != "bypass"
        key = store.cache_key(tier, body)
        if cacheable and (hit := store.cache_get(key, cfg.cache_ttl)):
            model = hit.get("model", "")
            store.log(
                ts=time.time(), tier=tier, upstream="cache", model=model, prompt_tokens=0,
                completion_tokens=0, cost=0.0, latency_ms=0, status=200, cached=1,
            )
            return JSONResponse(hit, headers=meta(tier, how, model, "hit"))

        target, response, started = await first_available(tier, body)
        if stream and response.status_code == 200:
            return StreamingResponse(
                relay(response, tier, target, started),
                media_type="text/event-stream",
                headers=meta(tier, how, target.model),
            )

        content = await response.aread()
        await response.aclose()
        seen: dict = {}
        if response.status_code == 200:
            try:
                data = json.loads(content)
            except ValueError:
                data = None
            if isinstance(data, dict):
                merge(seen, data)
                if cacheable:
                    store.cache_put(key, data)
        record(tier, target, response.status_code, started, seen)
        return Response(
            content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "application/json"),
            headers=meta(tier, how, target.model),
        )

    return app
