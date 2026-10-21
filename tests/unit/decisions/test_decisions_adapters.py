from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest
from aqp.decisions import DecisionRegistry, JevProvider, LocalLLMProvider, OpenAIDecisionsProvider
from aqp.decisions.adapters import jev, openai_decisions

OLLAMA = "http://ollama.test:11434"


def req(reg: DecisionRegistry, name: str) -> DecisionRequest:
    return reg.build_request(name, {"x": 1})


def chat(content: Any) -> httpx.Response:
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={"message": {"content": text}})


def local() -> LocalLLMProvider:
    return LocalLLMProvider(base_url=OLLAMA, model="llama3.2")


# ------------------------------------------------------------------ local
def test_local_model_from_llm_yaml() -> None:
    # config/llm.yaml: decision_tier=reasoning -> first ollama model of the reasoning tier
    p = LocalLLMProvider(base_url=OLLAMA)
    assert p.name == "local:qwen2.5:14b"


def test_decision_tier_defaults_to_light(tmp_path) -> None:
    from aqp.core.config import Settings
    from aqp.decisions.adapters.local import decision_model

    tiers = ("tiers:\n  light: {models: ['ollama/tiny']}\n"
             "  reasoning: {models: ['groq/x', 'ollama/big']}\n")
    (tmp_path / "llm.yaml").write_text(tiers)
    assert decision_model(Settings(config_dir=tmp_path)) == "tiny"
    (tmp_path / "llm.yaml").write_text("decision_tier: reasoning\n" + tiers)
    assert decision_model(Settings(config_dir=tmp_path)) == "big"


@respx.mock
def test_local_request_has_schema_format(registry: DecisionRegistry) -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=chat({"probability": 0.7, "rationale": "r"})
    )
    res = local().decide(req(registry, "data.price_jump_is_error"))
    body = json.loads(route.calls[0].request.content)
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0
    assert body["model"] == "llama3.2"
    assert body["format"]["properties"]["probability"]["maximum"] == 1
    assert "Context (JSON)" in body["messages"][1]["content"]
    assert "calibrated" in body["messages"][1]["content"]
    assert res.probability == 0.7 and res.provider == "local:llama3.2" and not res.calibrated


@respx.mock
def test_local_schema_per_kind(registry: DecisionRegistry) -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        side_effect=[
            chat({"probs": {"primary": 1, "secondary": 0, "neither": 0}, "rationale": ""}),
            chat({"score": 3, "confidence": 0.5, "rationale": ""}),
        ]
    )
    local().decide(req(registry, "data.source_conflict_winner"))
    local().decide(req(registry, "reporting.alert_severity"))
    f1 = json.loads(route.calls[0].request.content)["format"]
    f2 = json.loads(route.calls[1].request.content)["format"]
    assert set(f1["properties"]["probs"]["properties"]) == {"primary", "secondary", "neither"}
    assert f2["properties"]["score"]["minimum"] == 1 and f2["properties"]["score"]["maximum"] == 5


@respx.mock
def test_local_clips_and_retries_invalid_json(registry: DecisionRegistry) -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        side_effect=[chat("not json"), chat({"probability": 1.7, "rationale": "x"})]
    )
    res = local().decide(req(registry, "data.price_jump_is_error"))
    assert route.call_count == 2 and res.probability == 1.0


@respx.mock
def test_local_invalid_twice_raises(registry: DecisionRegistry) -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(return_value=chat("{broken"))
    with pytest.raises(DecisionError, match="invalid output"):
        local().decide(req(registry, "data.price_jump_is_error"))
    assert route.call_count == 2


@respx.mock
def test_local_choice_renormalised(registry: DecisionRegistry) -> None:
    respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=chat({"probs": {"primary": 3, "secondary": 1, "neither": -2}, "rationale": ""})
    )
    res = local().decide(req(registry, "data.source_conflict_winner"))
    assert res.choice_probs is not None
    assert res.choice_probs == pytest.approx({"primary": 0.75, "secondary": 0.25, "neither": 0.0})
    assert res.top_choice == "primary"


@respx.mock
def test_local_unknown_option_rejected(registry: DecisionRegistry) -> None:
    route = respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=chat({"probs": {"primary": 0.5, "bogus": 0.5}, "rationale": ""})
    )
    with pytest.raises(DecisionError):
        local().decide(req(registry, "data.source_conflict_winner"))
    assert route.call_count == 2


@respx.mock
def test_local_score_clipped(registry: DecisionRegistry) -> None:
    respx.post(f"{OLLAMA}/api/chat").mock(
        return_value=chat({"score": 99, "confidence": 2, "rationale": ""})
    )
    res = local().decide(req(registry, "reporting.alert_severity"))
    assert res.score == 5 and res.confidence == 1


@respx.mock
def test_local_http_error_is_decision_error(registry: DecisionRegistry) -> None:
    respx.post(f"{OLLAMA}/api/chat").mock(return_value=httpx.Response(500))
    with pytest.raises(DecisionError):
        local().decide(req(registry, "data.price_jump_is_error"))


@respx.mock
def test_local_available_and_cached() -> None:
    route = respx.get(f"{OLLAMA}/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
    )
    p = local()
    assert p.available() and p.available()
    assert route.call_count == 1  # cached 60s


@respx.mock
def test_local_unavailable_cases() -> None:
    respx.get(f"{OLLAMA}/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "other:1b"}]})
    )
    assert not local().available()
    respx.get(f"{OLLAMA}/api/tags").mock(side_effect=httpx.ConnectError("down"))
    assert not local().available()


# ----------------------------------------------------------------- openai
def test_unavailable_explicitly_without_key() -> None:
    class NoKey:
        openai_api_key = None
        jev_api_key = None
        openai_base_url = "http://o.test/v1"
        jev_base_url = "http://j.test/v1"

    assert not OpenAIDecisionsProvider(settings=NoKey()).available()  # type: ignore[arg-type]
    assert not JevProvider(settings=NoKey()).available()  # type: ignore[arg-type]
    assert OpenAIDecisionsProvider(api_key=SecretStr("k")).available()
    assert JevProvider(api_key=SecretStr("k")).available()


@respx.mock
def test_openai_predicate_roundtrip(registry: DecisionRegistry) -> None:
    route = respx.post("http://o.test/v1/decisions").mock(
        return_value=httpx.Response(200, json={"probability": 0.83})
    )
    p = OpenAIDecisionsProvider(api_key=SecretStr("sk-secret"), base_url="http://o.test/v1")
    r = req(registry, "data.price_jump_is_error")
    res = p.decide(r)
    sent = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer sk-secret"
    assert "sk-secret" not in str(sent.url)
    body = json.loads(sent.content)
    assert body == openai_decisions._to_payload(r)
    assert body["type"] == "predicate" and body["model"] == "gpt-6-luna" and body["question"]
    assert res.probability == 0.83 and res.provider == "openai_decisions"


@respx.mock
def test_openai_choice_and_score(registry: DecisionRegistry) -> None:
    respx.post("http://o.test/v1/decisions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"label": "primary", "confidence": 0.6},
                                  {"label": "secondary", "confidence": 0.2},
                                  {"label": "neither", "confidence": 0.2}]},
            ),
            httpx.Response(200, json={"score": 3.5}),
            httpx.Response(200, json={"choices": [{"label": "zzz", "confidence": 1.0}]}),
            httpx.Response(200, json={"unexpected": 1}),
        ]
    )
    p = OpenAIDecisionsProvider(api_key=SecretStr("k"), base_url="http://o.test/v1")
    c = p.decide(req(registry, "data.source_conflict_winner"))
    assert c.top_choice == "primary" and c.choice_probs is not None
    assert sum(c.choice_probs.values()) == pytest.approx(1.0)
    s = p.decide(req(registry, "reporting.alert_severity"))
    assert s.score == 3.5 and s.kind == DecisionKind.SCORE
    sent = openai_decisions._to_payload(req(registry, "reporting.alert_severity"))
    assert sent["scale"] == {"min": 1, "max": 5}
    with pytest.raises(DecisionError):
        p.decide(req(registry, "data.source_conflict_winner"))
    with pytest.raises(DecisionError):
        p.decide(req(registry, "data.price_jump_is_error"))


@respx.mock
def test_openai_http_error_hides_key(registry: DecisionRegistry) -> None:
    respx.post("http://o.test/v1/decisions").mock(return_value=httpx.Response(401))
    p = OpenAIDecisionsProvider(api_key=SecretStr("sk-secret"), base_url="http://o.test/v1")
    with pytest.raises(DecisionError) as ei:
        p.decide(req(registry, "data.price_jump_is_error"))
    assert "sk-secret" not in str(ei.value)


# --------------------------------------------------------------------- jev
@respx.mock
def test_jev_roundtrip(registry: DecisionRegistry) -> None:
    route = respx.post("http://j.test/v1/decide").mock(
        side_effect=[
            httpx.Response(200, json={"value": True, "probabilities": {"true": 0.9, "false": 0.1}}),
            httpx.Response(
                200,
                json={"value": "neither",
                      "probabilities": {"primary": 0.1, "secondary": 0.1, "neither": 0.8}},
            ),
            httpx.Response(200, json={"value": 4, "probabilities": {"confidence": 0.9}}),
            httpx.Response(200, json={"value": True}),
        ]
    )
    p = JevProvider(api_key=SecretStr("jev-secret"), base_url="http://j.test/v1")
    r = req(registry, "data.price_jump_is_error")
    assert p.decide(r).probability == 0.9
    sent = route.calls[0].request
    assert sent.headers["authorization"] == "Bearer jev-secret"
    assert "jev-secret" not in str(sent.url)
    assert json.loads(sent.content) == jev._to_payload(r)
    assert json.loads(sent.content)["answer_type"] == "predicate"
    assert p.decide(req(registry, "data.source_conflict_winner")).top_choice == "neither"
    s = p.decide(req(registry, "reporting.alert_severity"))
    assert s.score == 4 and s.confidence == 0.9
    with pytest.raises(DecisionError):
        p.decide(r)  # predicate response without probabilities
