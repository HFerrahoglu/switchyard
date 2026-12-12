import pytest

from switchyard.config import Config, Rule, Target, Upstream
from switchyard.router import estimate_tokens, pick_tier


@pytest.fixture
def cfg():
    return Config(
        upstreams={"a": Upstream("http://a")},
        tiers={"fast": [Target("a", "small")], "strong": [Target("a", "big")]},
        rules=[
            Rule("strong", min_tokens=100),
            Rule("strong", keywords=("refactor",)),
            Rule("strong", has_tools=True),
        ],
        default_tier="fast",
    )


def ask(text, **extra):
    return {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}


def test_short_prompt_uses_default_tier(cfg):
    assert pick_tier(cfg, ask("hello")) == "fast"


def test_long_prompt_goes_to_strong_tier(cfg):
    assert pick_tier(cfg, ask("x" * 400)) == "strong"


def test_keywords_only_look_at_last_user_message(cfg):
    body = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": "refactor this"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "thanks"},
        ],
    }
    assert pick_tier(cfg, body) == "fast"
    assert pick_tier(cfg, ask("please REFACTOR the parser")) == "strong"


def test_tool_calls_go_to_strong_tier(cfg):
    assert pick_tier(cfg, ask("hi", tools=[{"type": "function"}])) == "strong"


def test_explicit_tier_skips_rules(cfg):
    assert pick_tier(cfg, ask("x" * 400, model="fast")) == "fast"


def test_unknown_model_raises(cfg):
    with pytest.raises(KeyError):
        pick_tier(cfg, ask("hi", model="gpt-9"))


def test_token_estimate_reads_content_parts():
    messages = [{"role": "user", "content": [{"type": "text", "text": "abcd" * 10}, {"type": "image_url"}]}]
    assert estimate_tokens(messages) == 10
