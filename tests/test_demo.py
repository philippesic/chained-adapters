from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from chained_transformer import runtime as ct_runtime
from chained_transformer.data import user_turn
from chained_transformer.demo import resolve_demo_model, run_compare, stream_turn
from chained_transformer.generate import Session
from chained_transformer.model import Route
from chained_transformer.runtime import load, resolve_adapter, save


def _write_tiny_run(run_dir: Path, route: str, seed: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load("tiny", rank=2, targets="mlp", seed=seed, device="cpu")
    for p in model.weights().values():
        p.data.fill_(0.01 * (seed + 1))
    save(model, run_dir / "adapter.safetensors")
    manifest = {
        "model_snapshot": "tiny",
        "settings": {
            "route": route,
            "rank": 2,
            "targets": "mlp",
            "last_layers": None,
            "seed": seed,
            "device": "cpu",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_session_stream_matches_complete() -> None:
    model, tok = load("tiny", rank=2, targets="mlp", seed=0, device="cpu")
    prompt = user_turn("hello")
    s_complete = Session(model, tok, Route.PROSE)
    text_complete, _ = s_complete.complete(prompt, 12, temperature=0.0)

    s_stream = Session(model, tok, Route.PROSE)
    chunks = [piece for piece, _, _ in s_stream.stream(prompt, 12, temperature=0.0)]
    assert "".join(chunks) == text_complete
    assert s_stream.processed == s_complete.processed
    assert s_stream.stop == s_complete.stop


def test_demo_compose_and_compare(tmp_path: Path) -> None:
    thinker_dir = tmp_path / "thinker"
    writer_dir = tmp_path / "writer"
    _write_tiny_run(thinker_dir, "think", 1)
    _write_tiny_run(writer_dir, "prose", 2)

    model, tok, route, title = resolve_demo_model(
        base=None,
        adapter=None,
        thinker=thinker_dir,
        writer=writer_dir,
        route=None,
        device="cpu",
    )
    assert route == Route.COMPOSE
    assert "compose" in title
    buf = io.StringIO()
    session = Session(model, tok, route)
    stats = stream_turn(
        session,
        "2+2",
        system=None,
        first_turn=True,
        limit=8,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=0,
        color=False,
        out=buf,
    )
    assert stats["route"] == "compose"
    assert isinstance(stats["cache_tokens"], int) and stats["cache_tokens"] > 8
    assert "[THINK" in buf.getvalue()

    model_w, tok_w, route_w, _ = resolve_demo_model(
        base=None,
        adapter=writer_dir,
        thinker=None,
        writer=None,
        route=None,
        device="cpu",
    )
    assert route_w == Route.PROSE
    cmp_buf = io.StringIO()
    res = run_compare(
        model_w,
        tok_w,
        "hello",
        (Route.PROSE, Route.ALWAYS),
        system=None,
        limit=6,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=0,
        color=False,
        out=cmp_buf,
    )
    assert [r["route"] for r in res] == ["prose", "always"]
    assert "=== Route: prose" in cmp_buf.getvalue()
    assert "=== Route: always" in cmp_buf.getvalue()


def test_resolve_adapter_hf_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_repo = tmp_path / "hf_repo"
    _write_tiny_run(fake_repo / "thinker", "think", 1)
    seen: dict[str, object] = {}

    def fake_download(
        repo_id: str, *, allow_patterns: list[str], local_files_only: bool = False
    ) -> str:
        seen["repo_id"] = repo_id
        seen["allow_patterns"] = allow_patterns
        seen["local_files_only"] = local_files_only
        return str(fake_repo)

    monkeypatch.setattr(ct_runtime, "snapshot_download", fake_download)
    resolved = resolve_adapter("hf://philippesic/Qwen3-4B-Chained-Adapters/thinker")
    assert resolved == fake_repo / "thinker"
    assert seen == {
        "repo_id": "philippesic/Qwen3-4B-Chained-Adapters",
        "allow_patterns": ["thinker/*"],
        "local_files_only": False,
    }
    with pytest.raises(ValueError):
        resolve_adapter("hf://only-one-part")
