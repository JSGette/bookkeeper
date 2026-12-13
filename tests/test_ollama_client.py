"""Tests for ollama_client profile routing."""

from agents_rag.ollama_client import (
    _model_lock_for,
    chat_json,
    configure,
    is_code_path,
    pick_profile,
)


def test_is_code_path():
    assert is_code_path("pkg/foo.go")
    assert not is_code_path("notes/readme.md")


def test_pick_profile_tagger():
    assert pick_profile("tagger") == "fast"


def test_pick_profile_code_index():
    assert pick_profile("index_summary", path="a/b/c.py") == "code"
    assert pick_profile("index_summary", path="doc.md") == "fast"


def test_pick_profile_runtime():
    assert pick_profile("runtime", char_count=1000, code_heavy=False) == "fast"
    assert pick_profile("runtime", char_count=50_000, code_heavy=True) == "code"


def test_configure_profiles():
    configure({
        "ollama": {
            "models": {
                "fast": {"name": "gemma-test"},
                "code": {"name": "qwen-test"},
            },
        },
    })
    from agents_rag.ollama_client import get_profile
    assert get_profile("fast").name == "gemma-test"
    assert get_profile("code").name == "qwen-test"


def test_configure_profiles_preserves_missing_defaults():
    configure({"ollama": {"models": {"fast": {"name": "gemma-only"}}}})
    from agents_rag.ollama_client import get_profile

    assert get_profile("fast").name == "gemma-only"
    # Missing profile keeps a default fallback instead of raising.
    assert get_profile("code").name


def test_chat_json_unknown_profile_falls_back_to_fast(monkeypatch):
    configure({"ollama": {"models": {"fast": {"name": "gemma-fallback"}}}})

    seen = {}

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "{\"ok\": true}"}}

    def fake_post(_url, json, timeout):
        seen["model"] = json["model"]
        seen["timeout"] = timeout
        return FakeResp()

    monkeypatch.setattr("agents_rag.ollama_client.httpx.post", fake_post)
    out = chat_json("missing-profile", [{"role": "user", "content": "hi"}], {"type": "object"})

    assert out == {"ok": True}
    assert seen["model"] == "gemma-fallback"


def test_model_lock_is_scoped_per_model():
    lock_a1 = _model_lock_for("model-a")
    lock_a2 = _model_lock_for("model-a")
    lock_b = _model_lock_for("model-b")

    assert lock_a1 is lock_a2
    assert lock_a1 is not lock_b


def test_fast_profile_preserves_code_route(monkeypatch):
    from agents_rag import ollama_client as client

    monkeypatch.setattr(client, "_profiles", dict(client._profiles))
    configure({"ollama": {"models": {"fast": {"name": client.FAST_MODEL},
                                     "code": {"name": "custom:code"}}}})
    sent = []

    def post(url, json, timeout):
        sent.append(json)
        return client.httpx.Response(
            200, json={"message": {"content": "{}"}},
            request=client.httpx.Request("POST", url),
        )

    monkeypatch.setattr(client.httpx, "post", post)
    for task in ("tagger", "runtime"):
        assert chat_json(pick_profile(task, char_count=120), [], {}) == {}
    assert chat_json(pick_profile("index_summary", path="main.py"), [], {}) == {}
    assert all(call["model"] == client.FAST_MODEL and call["think"] is False
               for call in sent[:2])
    assert sent[2]["model"] == "custom:code" and "think" not in sent[2]
