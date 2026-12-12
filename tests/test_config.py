import pytest

from switchyard.config import load

BASE = """
upstreams:
  openrouter: {base_url: https://openrouter.ai/api/v1/}
tiers:
  fast: [{upstream: openrouter, model: small, price: {input: 0.1, output: 0.2}}]
  strong: [{upstream: openrouter, model: big}]
"""


def write(tmp_path, extra=""):
    path = tmp_path / "config.yaml"
    path.write_text(BASE + extra, encoding="utf-8")
    return path


def test_minimal_config_uses_the_first_tier_as_default(tmp_path):
    cfg = load(write(tmp_path))
    assert cfg.default_tier == "fast"
    assert cfg.upstreams["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert cfg.tiers["fast"][0].cost(1_000_000, 1_000_000) == pytest.approx(0.3)
    assert cfg.classifier is None


def test_classifier_is_loaded(tmp_path):
    cfg = load(write(tmp_path, """
routing:
  classifier:
    upstream: openrouter
    model: judge
    hard_tier: strong
    extra: {reasoning: {enabled: false}}
"""))
    assert cfg.classifier.hard_tier == "strong"
    assert cfg.classifier.target.extra == {"reasoning": {"enabled": False}}


@pytest.mark.parametrize("routing", [
    "routing: {classifier: {upstream: openrouter, model: judge, hard_tier: missing}}",
    "routing: {classifier: {upstream: nowhere, model: judge, hard_tier: strong}}",
    "routing: {default: missing}",
    "routing: {rules: [{tier: missing, min_tokens: 10}]}",
])
def test_bad_references_are_rejected(tmp_path, routing):
    with pytest.raises(ValueError):
        load(write(tmp_path, routing + "\n"))
