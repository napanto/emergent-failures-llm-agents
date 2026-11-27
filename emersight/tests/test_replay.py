import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from emersight.replay import (
    Cache,
    CachedModel,
    CacheMissError,
    Completion,
    Message,
    ModelCallError,
    OpenAICompatibleModel,
    Params,
    Request,
    ScriptedModel,
)


def echo(messages: Sequence[Message]) -> str:
    return "echo: " + messages[-1].content


PROMPT = [Message(role="system", content="be brief"), Message(role="user", content="hi")]


def test_request_key_is_stable_and_sensitive() -> None:
    a = Request(model="m", messages=tuple(PROMPT))
    b = Request(model="m", messages=tuple(PROMPT))
    c = Request(model="m", messages=tuple(PROMPT), params=Params(seed=1))
    d = Request(model="m", messages=tuple(reversed(PROMPT)))
    assert a.key() == b.key()
    assert len({a.key(), c.key(), d.key()}) == 3


def test_scripted_model_applies_policy() -> None:
    model = ScriptedModel(echo)
    completion = model.complete(PROMPT)
    assert completion.text == "echo: hi"
    assert completion.model == "scripted"
    assert completion.cached is False


def test_cached_model_records_then_replays(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "cache")
    calls: list[int] = []

    def counting(messages: Sequence[Message]) -> str:
        calls.append(1)
        return echo(messages)

    model = CachedModel(ScriptedModel(counting), cache)
    first = model.complete(PROMPT)
    second = model.complete(PROMPT)
    assert first.text == second.text == "echo: hi"
    assert first.cached is False
    assert second.cached is True
    assert len(calls) == 1
    assert (model.hits, model.misses) == (1, 1)
    assert len(cache) == 1
    entry = json.loads(next(cache.root.glob("*/*.json")).read_text())
    assert entry["request"]["model"] == "scripted"
    assert entry["completion"]["cached"] is False


def test_replay_only_refuses_to_call_the_backend(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "cache")
    CachedModel(ScriptedModel(echo), cache).complete(PROMPT)
    replay = CachedModel(ScriptedModel(echo), cache, replay_only=True)
    assert replay.complete(PROMPT).cached is True
    with pytest.raises(CacheMissError):
        replay.complete([Message(role="user", content="other")])


def test_cache_key_includes_the_model_identity(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "cache")
    CachedModel(ScriptedModel(echo, model_id="a"), cache).complete(PROMPT)
    other = CachedModel(ScriptedModel(echo, model_id="b"), cache)
    other.complete(PROMPT)
    assert other.misses == 1
    assert len(cache) == 2


def _endpoint(statuses: list[int]) -> tuple[httpx.MockTransport, list[dict[str, object]]]:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        status = statuses.pop(0)
        if status != 200:
            return httpx.Response(status, text="try later")
        return httpx.Response(
            200,
            json={
                "model": "vendor/model-1",
                "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1},
            },
        )

    return httpx.MockTransport(handler), bodies


def test_http_model_posts_the_request_and_parses_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    transport, bodies = _endpoint([200])
    model = OpenAICompatibleModel(
        "model-1", "http://test/v1/", api_key_env="TEST_KEY", transport=transport
    )
    completion = model.complete(PROMPT, Params(seed=3, max_tokens=5))
    assert completion == Completion(
        text="pong",
        model="vendor/model-1",
        usage={"prompt_tokens": 7, "completion_tokens": 1},  # type: ignore[arg-type]
        finish_reason="stop",
    )
    assert bodies == [
        {
            "model": "model-1",
            "messages": [m.model_dump() for m in PROMPT],
            "temperature": 0.0,
            "max_tokens": 5,
            "seed": 3,
        }
    ]


def test_http_model_retries_transient_failures() -> None:
    transport, bodies = _endpoint([503, 429, 200])
    model = OpenAICompatibleModel(
        "m", "http://test/v1", api_key_env=None, transport=transport, backoff=0.0
    )
    assert model.complete(PROMPT).text == "pong"
    assert len(bodies) == 3


def test_http_model_gives_up_and_reports() -> None:
    transport, _ = _endpoint([500, 500])
    model = OpenAICompatibleModel(
        "m", "http://test/v1", api_key_env=None, transport=transport, max_attempts=2, backoff=0.0
    )
    with pytest.raises(ModelCallError, match="2 attempts"):
        model.complete(PROMPT)


def test_http_model_fails_fast_on_client_errors() -> None:
    transport, _ = _endpoint([401])
    model = OpenAICompatibleModel("m", "http://test/v1", api_key_env=None, transport=transport)
    with pytest.raises(ModelCallError, match="HTTP 401"):
        model.complete(PROMPT)


def test_http_model_requires_the_key_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ModelCallError, match="MISSING_KEY"):
        OpenAICompatibleModel("m", "http://test/v1", api_key_env="MISSING_KEY")
