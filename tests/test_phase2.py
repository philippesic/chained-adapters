from __future__ import annotations

import json
from pathlib import Path

from chained_transformer.model import Route
from chained_transformer.runtime import load, save
from evals.multiturn import load_model_for_multiturn
from tools.build_phase2_data import _split_think
from tools.run_phase2 import _bs_for, _resolve_p2


def _make_run(path: Path, route: str, seed: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model, _ = load("tiny", rank=2, targets="mlp", seed=seed, device="cpu")
    save(model, path / "adapter.safetensors")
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
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_multiturn_loads_compose(tmp_path: Path) -> None:
    thinker = tmp_path / "t"
    writer = tmp_path / "w"
    _make_run(thinker, "think", 0)
    _make_run(writer, "prose", 1)
    model, _, route = load_model_for_multiturn(
        base=None, adapter=None, route=None, device="cpu", thinker=thinker, writer=writer
    )
    assert route == Route.COMPOSE
    assert set(model.adapter_counts) == {"think", "writer"}


def test_phase2_helpers(tmp_path: Path) -> None:
    assert _split_think("sample-key") in {"train", "dev"}
    assert _bs_for(3072, 6, True) == 10
    assert _bs_for(4096, 6, True) == 8
    assert _bs_for(6144, 8, True) == 6
    assert _bs_for(3072, 4, False) == 4
    cond = _resolve_p2("compose__think_3e4", tmp_path / "runs", tmp_path / "w", "tiny")
    assert cond["route"] == "compose"
    assert cond["thinker"] == tmp_path / "runs" / "think_3e4"
    assert cond["writer"] == tmp_path / "w"
