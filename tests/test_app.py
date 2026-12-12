import json

import httpx
import pytest
from fastapi.testclient import TestClient

from switchyard.app import create_app
from switchyard.config import Classifier, Config, Rule, Target, Upstream

URL = "/v1/chat/completions"


def completion(model, prompt_tokens=1000, completion_tokens=500):
    return {
        "id": "cmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def ok(request):
    return httpx.Response(200, json=completion(json.loads(request.content)["model"]))


def ask(**extra):
    return {"model": "auto", "messages": [{"role": "user", "content": "hi"}], **extra}


@pytest.fixture
def make(tmp_path):
    def factory(handler, **overrides):
        settings = {
            "upstreams": {"primary": Upstream("http://primary"), "backup": Upstream("http://backup")},
            "tiers": {"fast": [Target("primary", "small", 1.0, 2.0), Target("backup", "small-backup", 1.0, 2.0)]},
            "rules": [],
            "default_tier": "fast",
            "db_path": str(tmp_path / "test.db"),
        }
        cfg = Config(**{**settings, **overrides})
        calls = []

        def spy(request):
            calls.append(request)
            return handler(request)

        transport = httpx.MockTransport(spy)
        return TestClient(create_app(cfg, httpx.AsyncClient(transport=transport))), calls

    return factory


def test_proxies_to_first_target(make):
    client, calls = make(ok)
    r = client.post(URL, json=ask())
    assert r.status_code == 200
    assert r.json()["model"] == "small"
    assert r.headers["x-switchyard-tier"] == "fast"
    assert str(calls[0].url) == "http://primary/chat/completions"


def test_falls_back_on_server_error(make):
    client, _ = make(lambda req: httpx.Response(503) if req.url.host == "primary" else ok(req))
    r = client.post(URL, json=ask())
    assert r.json()["model"] == "small-backup"
    assert r.headers["x-switchyard-model"] == "small-backup"


def test_falls_back_on_connection_error(make):
    def handler(request):
        if request.url.host == "primary":
            raise httpx.ConnectError("refused", request=request)
        return ok(request)

    client, _ = make(handler)
    assert client.post(URL, json=ask()).json()["model"] == "small-backup"


def test_falls_back_when_an_upstream_rejects_its_key(make):
    client, _ = make(lambda req: httpx.Response(401) if req.url.host == "primary" else ok(req))
    assert client.post(URL, json=ask()).json()["model"] == "small-backup"


def test_client_errors_are_returned_without_retry(make):
    client, calls = make(lambda req: httpx.Response(400, json={"error": "bad request"}))
    r = client.post(URL, json=ask())
    assert r.status_code == 400
    assert len(calls) == 1


def test_returns_502_when_every_target_fails(make):
    client, calls = make(lambda req: httpx.Response(500))
    r = client.post(URL, json=ask())
    assert r.status_code == 502
    assert len(calls) == 2


def test_identical_deterministic_requests_are_served_from_cache(make):
    client, calls = make(ok, cache_ttl=60)
    first = client.post(URL, json=ask(temperature=0))
    second = client.post(URL, json=ask(temperature=0))
    assert second.headers["x-switchyard-cache"] == "hit"
    assert second.json() == first.json()
    assert len(calls) == 1


def test_sampled_requests_are_not_cached(make):
    client, calls = make(ok, cache_ttl=60)
    client.post(URL, json=ask())
    client.post(URL, json=ask())
    client.post(URL, json=ask(temperature=0.7))
    client.post(URL, json=ask(temperature=0.7))
    assert len(calls) == 4


def test_cache_can_be_forced_or_bypassed(make):
    client, calls = make(ok, cache_ttl=60)
    client.post(URL, json=ask(), headers={"x-switchyard-cache": "force"})
    assert client.post(URL, json=ask(), headers={"x-switchyard-cache": "force"}).headers["x-switchyard-cache"] == "hit"
    client.post(URL, json=ask(temperature=0), headers={"x-switchyard-cache": "bypass"})
    assert len(calls) == 2


def test_daily_budget_blocks_further_requests(make):
    client, _ = make(ok, daily_budget=0.001)
    assert client.post(URL, json=ask()).status_code == 200
    assert client.post(URL, json=ask()).status_code == 429


def test_stream_is_relayed_and_usage_recorded(make):
    chunks = [
        {"choices": [{"delta": {"content": "he"}}]},
        {"choices": [{"delta": {"content": "llo"}}]},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 500}},
    ]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    def handler(request):
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    client, _ = make(handler)
    with client.stream("POST", URL, json=ask(stream=True)) as r:
        body = "".join(r.iter_text())
    assert '"llo"' in body
    assert body.rstrip().endswith("data: [DONE]")
    assert client.get("/stats").json()["spent_today"] == pytest.approx(0.002)


def test_api_key_is_required_when_configured(make):
    client, _ = make(ok, api_key="secret")
    assert client.post(URL, json=ask()).status_code == 401
    assert client.post(URL, json=ask(), headers={"authorization": "Bearer secret"}).status_code == 200


def test_unknown_model_is_rejected_before_any_upstream_call(make):
    client, calls = make(ok)
    assert client.post(URL, json=ask(model="gpt-9")).status_code == 404
    assert not calls


def test_truncation_and_provider_are_recorded(make):
    def handler(request):
        body = completion(json.loads(request.content)["model"])
        body["provider"] = "DeepInfra"
        body["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=body)

    client, _ = make(handler)
    client.post(URL, json=ask())
    client.post(URL, json=ask())
    stats = client.get("/stats").json()
    assert stats["models"][0]["truncated"] == 2
    assert stats["providers"] == [{
        "model": "small", "provider": "DeepInfra", "requests": 2, "truncated": 2,
        "truncated_rate": 1.0, "avg_latency_ms": stats["providers"][0]["avg_latency_ms"],
        "cost": pytest.approx(0.004),
    }]


def test_stream_records_finish_reason_and_provider(make):
    chunks = [
        {"provider": "Morph", "choices": [{"delta": {"content": "hi"}}]},
        {"provider": "Morph", "choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"provider": "Morph", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
    ]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    client, _ = make(lambda req: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    with client.stream("POST", URL, json=ask(stream=True)) as r:
        "".join(r.iter_text())
    provider = client.get("/stats").json()["providers"][0]
    assert (provider["provider"], provider["truncated"]) == ("Morph", 0)


def test_old_databases_gain_the_new_columns(tmp_path):
    import sqlite3

    from switchyard.store import Store

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("create table requests (ts real, tier text, upstream text, model text, prompt_tokens integer, "
                "completion_tokens integer, cost real, latency_ms integer, status integer, cached integer)")
    old.commit()
    old.close()
    store = Store(str(path))
    store.log(ts=0.0, tier="t", upstream="u", model="m", prompt_tokens=0, completion_tokens=0, cost=0.0,
              latency_ms=0, status=200, cached=0, provider="P", finish_reason="stop")


def test_stats_group_spend_by_model(make):
    client, _ = make(lambda req: httpx.Response(503) if req.url.host == "primary" else ok(req))
    client.post(URL, json=ask())
    stats = {row["model"]: row for row in client.get("/stats").json()["models"]}
    assert stats["small"]["errors"] == 1
    assert stats["small"]["truncated"] == 0
    assert stats["small-backup"]["cost"] == pytest.approx(0.002)


def judged(verdict):
    def handler(request):
        model = json.loads(request.content)["model"]
        if model == "judge":
            if verdict is None:
                return httpx.Response(500)
            return httpx.Response(200, json={**completion("judge", 20, 1), "choices": [{"message": {"content": verdict}}]})
        return ok(request)

    return handler


CLASSIFIED = {
    "tiers": {"fast": [Target("primary", "small")], "strong": [Target("primary", "big")]},
    "classifier": Classifier(Target("primary", "judge", 1.0, 2.0), hard_tier="strong"),
}


@pytest.mark.parametrize(("verdict", "model"), [("hard", "big"), ("Hard.", "big"), ("easy", "small"), (None, "small")])
def test_classifier_picks_the_tier_for_unmatched_auto_requests(make, verdict, model):
    client, calls = make(judged(verdict), **CLASSIFIED)
    r = client.post(URL, json=ask())
    assert r.json()["model"] == model
    assert r.headers["x-switchyard-route"] == "classifier"
    assert [json.loads(c.content)["model"] for c in calls] == ["judge", model]


def test_classifier_cost_is_tracked(make):
    client, _ = make(judged("easy"), **CLASSIFIED)
    client.post(URL, json=ask())
    stats = {row["model"]: row for row in client.get("/stats").json()["models"]}
    assert stats["judge"]["cost"] == pytest.approx(0.000022)
    assert stats["judge"]["tier"] == "classifier"


def test_rules_and_explicit_tiers_skip_the_classifier(make):
    client, calls = make(judged("easy"), rules=[Rule("strong", keywords=("prove",))], **CLASSIFIED)
    by_rule = client.post(URL, json={"model": "auto", "messages": [{"role": "user", "content": "prove it"}]})
    explicit = client.post(URL, json=ask(model="fast"))
    assert (by_rule.headers["x-switchyard-route"], explicit.headers["x-switchyard-route"]) == ("rule", "explicit")
    assert all(json.loads(c.content)["model"] != "judge" for c in calls)
