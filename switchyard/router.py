from __future__ import annotations

from .config import Config, Rule


def text_of(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(text_of(m)) for m in messages) // 4


def matches(rule: Rule, body: dict) -> bool:
    messages = body.get("messages", [])
    if rule.min_tokens is not None and estimate_tokens(messages) < rule.min_tokens:
        return False
    if rule.has_tools is not None and bool(body.get("tools")) != rule.has_tools:
        return False
    if rule.keywords:
        last = last_user_text(body).lower()
        return any(k in last for k in rule.keywords)
    return True


def last_user_text(body: dict) -> str:
    return next((text_of(m) for m in reversed(body.get("messages", [])) if m.get("role") == "user"), "")


def route(cfg: Config, body: dict) -> tuple[str | None, str]:
    """Return (tier, how it was chosen). The tier is None for an 'auto' request no rule matched."""
    model = body.get("model") or "auto"
    if model in cfg.tiers:
        return model, "explicit"
    if model != "auto":
        raise KeyError(model)
    tier = next((r.tier for r in cfg.rules if matches(r, body)), None)
    return tier, "rule" if tier else "default"


def pick_tier(cfg: Config, body: dict) -> str:
    return route(cfg, body)[0] or cfg.default_tier
