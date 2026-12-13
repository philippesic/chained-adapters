from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from chained_transformer.__main__ import main
from evals import math500
from evals.predict import predict
from evals.run import grade
from evals.types import Loaded, Problem


def test_train_predict_and_compose_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = {}
    for name, extra in (
        ("prose", ["--route", "prose", "--last-layers", "2"]),
        ("think", ["--route", "think", "--rank", "4"]),
        ("plain", ["--route", "always", "--supervise", "prose"]),
    ):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", ["train", "--out", str(out), "--accumulate", "2", *extra])
        main()
        assert (out / "adapter.safetensors").exists()
        assert len(json.loads((out / "losses.json").read_text())) == 1
        runs[name] = out
    with pytest.raises(FileExistsError):
        main()

    problems = [Problem("math500", "p0", "2+2?"), Problem("math500", "p1", "3+3?")]

    base_out = tmp_path / "base.jsonl"
    predict(problems, 4, base_out, base="tiny", system="Speak like a caveman.", batch_size=2)
    base_rows = [json.loads(line) for line in base_out.read_text().splitlines()]
    assert all(r["route"] == "base" and r["active"] == {} and r["calls"] == {} for r in base_rows)
    assert all(r["system"] == "Speak like a caveman." for r in base_rows)

    prose_out = tmp_path / "prose.jsonl"
    predict(problems, 4, prose_out, adapter=runs["prose"], batch_size=2)
    prose_rows = [json.loads(line) for line in prose_out.read_text().splitlines()]
    assert all(r["route"] == "prose" and r["active"] == {} for r in prose_rows)

    static_out = tmp_path / "static.jsonl"
    predict(problems, 4, static_out, adapter=runs["prose"], route="always", batch_size=2)
    static_rows = [json.loads(line) for line in static_out.read_text().splitlines()]
    assert all(r["route"] == "always" and r["active"]["adapter"] > 0 for r in static_rows)
    assert all(r["calls"]["adapter"] > 0 for r in static_rows)

    compose_out = tmp_path / "compose.jsonl"
    predict(
        problems,
        4,
        compose_out,
        thinker=runs["think"],
        writer=runs["prose"],
        batch_size=2,
    )
    compose_rows = [json.loads(line) for line in compose_out.read_text().splitlines()]
    assert all(r["route"] == "compose" and r["active"]["think"] == 4 for r in compose_rows)
    assert all("writer" not in r["active"] for r in compose_rows)


def test_prediction_resume_replays_only_partial_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--route", "prose", "--out", str(out)])
    main()
    prompts = [Problem("math500", str(i), "hi" * (i + 1)) for i in range(5)]
    path = out / "answers.jsonl"
    predict(prompts, 4, path, adapter=out, route="always", batch_size=2)
    expected = path.read_bytes()
    lines = expected.splitlines(keepends=True)
    assert all(json.loads(line)["calls"]["adapter"] > 0 for line in lines)
    path.write_bytes(b"".join(lines[:3]) + lines[3][:15])
    with pytest.raises(ValueError, match="cannot resume"):
        predict(prompts, 4, path, adapter=out, route="always", batch_size=1, resume=True)
    predict(prompts, 4, path, adapter=out, route="always", batch_size=2, resume=True)
    assert path.read_bytes() == expected
    predict(prompts, 4, path, adapter=out, route="always", batch_size=2, resume=True)
    assert path.read_bytes() == expected
    path.write_bytes(b'{"task_id": "unrelated"}')
    with pytest.raises(ValueError, match="unrecognized"):
        predict(prompts, 4, path, adapter=out, route="always", batch_size=2, resume=True)
    assert path.read_bytes() == b'{"task_id": "unrelated"}'


def test_grade_every_selected_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench = math500.BENCHMARK
    problems = [Problem("math500", i, "2+2", {"answer": "4"}) for i in ("x", "y")]
    monkeypatch.setattr(bench, "load", lambda limit, source: Loaded(problems, {}))
    responses = {"x": "<think>ok</think>\\boxed{4}", "y": "<think>\\boxed{4}"}
    with pytest.raises(ValueError, match="exactly one"):
        grade(bench, ["x"], responses, tmp_path / "missing")
    scores = grade(bench, ["y", "x"], responses, tmp_path / "grades")
    assert [s.passed for s in scores] == [False, True]
