from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Upstream:
    base_url: str
    api_key: str | None = None
    timeout: float = 60.0


@dataclass(frozen=True)
class Target:
    upstream: str
    model: str
    price_in: float = 0.0
    price_out: float = 0.0
    extra: dict = field(default_factory=dict)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000


@dataclass(frozen=True)
class Rule:
    tier: str
    min_tokens: int | None = None
    keywords: tuple[str, ...] = ()
    has_tools: bool | None = None


@dataclass(frozen=True)
class Classifier:
    target: Target
    hard_tier: str


@dataclass
class Config:
    upstreams: dict[str, Upstream]
    tiers: dict[str, list[Target]]
    rules: list[Rule]
    default_tier: str
    classifier: Classifier | None = None
    daily_budget: float | None = None
    cache_ttl: int = 0
    db_path: str = "switchyard.db"
    api_key: str | None = None


def load_env(path: str | Path = ".env") -> None:
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def target(raw: dict) -> Target:
    price = raw.get("price", {})
    return Target(
        upstream=raw["upstream"],
        model=raw["model"],
        price_in=price.get("input", 0.0),
        price_out=price.get("output", 0.0),
        extra=raw.get("extra", {}),
    )


def load(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    upstreams = {
        name: Upstream(
            base_url=u["base_url"].rstrip("/"),
            api_key=os.getenv(u["api_key_env"]) if "api_key_env" in u else None,
            timeout=u.get("timeout", 60.0),
        )
        for name, u in raw["upstreams"].items()
    }
    tiers = {name: [target(t) for t in targets] for name, targets in raw["tiers"].items()}
    routing = raw.get("routing", {})
    rules = [
        Rule(
            tier=r["tier"],
            min_tokens=r.get("min_tokens"),
            keywords=tuple(k.lower() for k in r.get("keywords", [])),
            has_tools=r.get("has_tools"),
        )
        for r in routing.get("rules", [])
    ]
    default_tier = routing.get("default", next(iter(tiers)))
    classifier = None
    if "classifier" in routing:
        raw_classifier = routing["classifier"]
        classifier = Classifier(target=target(raw_classifier), hard_tier=raw_classifier["hard_tier"])

    targets = [(tier, t) for tier, ts in tiers.items() for t in ts]
    if classifier:
        targets.append(("classifier", classifier.target))
    for tier, t in targets:
        if t.upstream not in upstreams:
            raise ValueError(f"{tier!r} uses unknown upstream {t.upstream!r}")
    for name in (default_tier, *(r.tier for r in rules), *([classifier.hard_tier] if classifier else [])):
        if name not in tiers:
            raise ValueError(f"unknown tier {name!r}")

    return Config(
        upstreams=upstreams,
        tiers=tiers,
        rules=rules,
        default_tier=default_tier,
        classifier=classifier,
        daily_budget=raw.get("budget", {}).get("daily_usd"),
        cache_ttl=raw.get("cache", {}).get("ttl_seconds", 0),
        db_path=raw.get("database", "switchyard.db"),
        api_key=os.getenv("SWITCHYARD_API_KEY"),
    )
