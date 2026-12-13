from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from chained_transformer.data import Example, encode, read_examples, sequence, user_turn
from chained_transformer.generate import Session, complete_batch
from chained_transformer.model import Route
from chained_transformer.modes import Mode
from chained_transformer.runtime import load, load_base, restore, save
from chained_transformer.train import Recipe, scores

ROWS = read_examples(Path("examples/demo.jsonl"))
ROW = ROWS[0]


def test_example_guards(tmp_path: Path) -> None:
    for changes in (
        {"thinking": " "},
        {"prompt": "<|im_start|>"},
        {"system": "</think>"},
        {"answer": "```python\nx = 1"},
        {"split": "test"},
    ):
        with pytest.raises(ValueError):
            Example(**{**asdict(ROW), **changes})
    path = tmp_path / "examples.jsonl"
    path.write_text("\n".join(json.dumps(asdict(r)) for r in (ROW, ROW)))
    with pytest.raises(ValueError, match="duplicate"):
        read_examples(path)
    cross = replace(ROW, id="other", split="dev")
    path.write_text("\n".join(json.dumps(asdict(r)) for r in (ROW, cross)))
    with pytest.raises(ValueError, match=":2: .*crosses splits"):
        read_examples(path)


@pytest.mark.parametrize(
    ("targets", "last_layers", "count"),
    [("mlp", None, 12), ("qo+mlp", None, 20), ("all", None, 28), ("mlp", 2, 6)],
)
def test_training_and_cached_switches(
    targets: str, last_layers: int | None, count: int, tmp_path: Path
) -> None:
    model, tok = load("tiny", 4, targets, 5, "cpu", last_layers=last_layers)
    assert model.adapter_counts["adapter"] == count
    assert all(k.endswith(("down.weight", "up.weight")) for k in model.weights())
    seq = sequence(ROW, tok)
    prefix = encode(tok, ROW.handoff)
    prose_start = len(prefix) - 1
    first_code = ROW.answer.index("len(items)\n```") + len(prefix) + 2
    assert seq.modes[prose_start] == Mode.PROSE
    assert seq.modes[first_code - 1] == Mode.TECHNICAL
    base = model(seq.ids, seq.modes, Route.BASE).logits
    assert model.routing.total_calls == 0
    torch.testing.assert_close(model(seq.ids, seq.modes, Route.PROSE).logits, base)
    optimizer = torch.optim.AdamW(model.weights().values(), lr=0.01)
    loss = Recipe("prose").loss(model, tok, ROW, Route.PROSE)
    loss.backward()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0
        for k, p in model.weights().items()
        if k.endswith("up.weight")
    )
    optimizer.step()
    assert Recipe("prose").loss(model, tok, ROW, Route.PROSE) < loss
    calls = model.routing.total_calls
    assert torch.equal(model(seq.ids, seq.modes, Route.BASE).logits, base)
    assert model.routing.total_calls == calls
    routed = model(seq.ids, seq.modes, Route.PROSE).logits
    assert torch.equal(routed[:, :prose_start], base[:, :prose_start])
    assert not torch.equal(routed[:, prose_start], base[:, prose_start])
    answer_routed = model(seq.ids, seq.modes, Route.ANSWER).logits
    assert torch.equal(answer_routed[:, : first_code - 1], routed[:, : first_code - 1])
    assert not torch.equal(answer_routed[:, first_code - 1], routed[:, first_code - 1])
    assert not torch.equal(
        model(seq.ids, seq.modes, Route.ALWAYS).logits[:, :prose_start], base[:, :prose_start]
    )
    save(model, tmp_path / "adapter.safetensors")
    new, _ = load("tiny", 4, targets, 5, "cpu", last_layers=last_layers)
    restore(new, tmp_path / "adapter.safetensors")
    session = Session(new, tok, Route.PROSE)
    session.advance(seq.ids[:prose_start])
    assert session.total_active == 0 and new.routing.total_calls == 0
    for i in range(prose_start, len(seq.ids)):
        token = session.advance([seq.ids[i]])
        torch.testing.assert_close(token, routed[0, i], atol=1e-6, rtol=1e-5)
        expected_active = sum(m == Mode.PROSE for m in seq.modes[: i + 1])
        assert session.active.get("adapter", 0) == expected_active
    assert new.routing.calls["adapter"] == sum(m == Mode.PROSE for m in seq.modes) * count
    follow = encode(tok, "\n" + ROWS[-1].prefix)
    result = session.advance(follow)
    assert session.active["adapter"] == sum(m == Mode.PROSE for m in seq.modes)
    follow_modes = [Mode.PROMPT] * (len(follow) - 1) + [Mode.THINK]
    combined = new(seq.ids + follow, seq.modes + follow_modes, Route.PROSE)
    torch.testing.assert_close(result, combined.logits[0, -1])


def test_compose_independent_thinker_and_writer(tmp_path: Path) -> None:
    thinker, tok = load("tiny", 4, "qo+mlp", 5, "cpu")
    writer, _ = load("tiny", 2, "mlp", 5, "cpu", last_layers=2)
    with torch.no_grad():
        for p in thinker.weights().values():
            p.normal_(0, 0.08)
        for p in writer.weights().values():
            p.normal_(0, 0.08)
    save(thinker, tmp_path / "think.safetensors")
    save(writer, tmp_path / "writer.safetensors")
    composed, _ = load_base("tiny", 5, "cpu")
    composed.add_adapter("think", 4, "qo+mlp")
    composed.add_adapter("writer", 2, "mlp", last_layers=2)
    restore(composed, tmp_path / "think.safetensors", "think")
    restore(composed, tmp_path / "writer.safetensors", "writer")
    seq = sequence(ROW, tok)
    base_logits = composed(seq.ids, seq.modes, Route.BASE).logits
    full_logits = composed(seq.ids, seq.modes, Route.COMPOSE).logits
    prompt_end = seq.prompt_length - 1
    assert torch.equal(full_logits[:, :prompt_end], base_logits[:, :prompt_end])
    assert not torch.equal(full_logits[:, prompt_end], base_logits[:, prompt_end])
    session = Session(composed, tok, Route.COMPOSE)
    before = composed.routing.total_calls
    session.advance(seq.ids[:prompt_end])
    assert session.total_active == 0 and composed.routing.total_calls == before
    for i in range(prompt_end, len(seq.ids)):
        token = session.advance([seq.ids[i]])
        torch.testing.assert_close(token, full_logits[0, i], atol=1e-6, rtol=1e-5)
    assert session.active["think"] == sum(m == Mode.THINK for m in seq.modes)
    assert session.active["writer"] == sum(m == Mode.PROSE for m in seq.modes)


@pytest.mark.parametrize(
    ("route", "supervise"),
    [
        (Route.PROSE, "prose"),
        (Route.ANSWER, "answer"),
        (Route.THINK, "think"),
        (Route.ALWAYS, "prose"),
    ],
)
def test_recomputed_gradients_match_full_projection(route: Route, supervise: str) -> None:
    model, tok = load("tiny", 4, "qo+mlp", 5, "cpu")
    with torch.no_grad():
        for k, p in model.weights().items():
            if k.endswith("up.weight"):
                p.normal_(0, 0.04)
    seq = sequence(ROW, tok)
    start = seq.prompt_length - 1
    ids = seq.ids[:-1]
    modes = seq.modes[:-1]
    with torch.no_grad():
        prior = model(ids, modes, Route.BASE).logits[0, start:].log_softmax(-1)
    logp = model(ids, modes, route).logits[0, start:].log_softmax(-1)
    expected = logp.gather(1, torch.tensor(seq.ids[start + 1 :])[:, None]).flatten()
    divergence = torch.nn.functional.kl_div(logp, prior, log_target=True, reduction="none").sum(-1)
    (divergence - expected).mean().backward()
    gradients = {name: p.grad.clone() for name, p in model.weights().items() if p.grad is not None}
    assert gradients.keys() == model.weights().keys()
    model.zero_grad(set_to_none=True)
    model.checkpoint_layers()
    model.train()
    widths = []
    hook = model.base.lm_head.register_forward_pre_hook(
        lambda _, args: widths.append(args[0].shape[0])
    )
    actual, kl = scores(model, seq, route, target_modes=None, reference=True, chunk=11)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(kl, divergence)
    calls = model.routing.total_calls
    (kl - actual).mean().backward()
    hook.remove()
    assert max(widths) == 11 and model.routing.total_calls > calls
    assert not model.routing.active
    for name, p in model.weights().items():
        torch.testing.assert_close(p.grad, gradients[name], atol=1e-6, rtol=1e-4)
    loss = Recipe(supervise=supervise).loss(model, tok, ROW, route)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("route", list(Route))
def test_batched_decode_matches_separate_prefixes(route: Route) -> None:
    model, tok = load_base("tiny", 123, "cpu")
    for slot in ("adapter", "think", "writer"):
        model.add_adapter(slot, 4, "qo+mlp")
        with torch.no_grad():
            for k, p in model.weights(slot).items():
                if k.endswith("up.weight"):
                    p.normal_(0, 0.2)
    prompts = [
        user_turn(ROW.prompt, "Speak like a caveman."),
        ROWS[-1].handoff,
        ROW.handoff + "\n\n```python\n",
    ]
    batched = complete_batch(model, tok, route, prompts, 8)
    for result, prefix in zip(batched, prompts, strict=True):
        session = Session(model, tok, route)
        expected, done = session.complete(prefix, 8)
        assert result.response == expected and done == (result.stop == "turn_end")
        assert result.stop == session.stop
        assert set(result.calls) == set(result.active)
        assert all(result.calls[slot] > 0 for slot in result.active)
    if route == Route.BASE:
        assert model.routing.total_calls == 0
    if route == Route.PROSE:
        assert [r.active.get("adapter", 0) for r in batched] == [0, 8, len("\n\n```python\n")]
    if route == Route.COMPOSE:
        assert batched[0].active.get("think", 0) == 8
        assert batched[0].active.get("writer", 0) == 0
        assert batched[1].active.get("writer", 0) == 8


def test_sampling_is_reproducible_by_seed() -> None:
    model, tok = load_base("tiny", 7, "cpu")
    prompt = user_turn("2+2?")
    a = complete_batch(
        model, tok, Route.BASE, [prompt], 12, temperature=0.8, top_p=0.9, top_k=20, seed=42
    )
    b = complete_batch(
        model, tok, Route.BASE, [prompt], 12, temperature=0.8, top_p=0.9, top_k=20, seed=42
    )
    c = complete_batch(
        model, tok, Route.BASE, [prompt], 12, temperature=0.8, top_p=0.9, top_k=20, seed=99
    )
    assert a[0].response == b[0].response
    assert a[0].response != c[0].response


@pytest.mark.parametrize(
    ("route", "supervise", "replay", "kl"),
    [
        (Route.PROSE, "prose", 0.25, 0.1),
        (Route.PROSE, "prose", 0.0, 0.0),
        (Route.ANSWER, "prose", 0.25, 0.1),
        (Route.ANSWER, "answer", 0.25, 0.1),
        (Route.THINK, "think", 0.25, 0.1),
        (Route.ALWAYS, "prose", 0.25, 0.1),
    ],
)
def test_selective_recipe_loss_matches_full_projection_gradients(
    route: Route, supervise: str, replay: float, kl: float
) -> None:
    from chained_transformer.train import SUPERVISE_MODES

    model, tok = load("tiny", 4, "qo+mlp", 5, "cpu")
    with torch.no_grad():
        for k, p in model.weights().items():
            if k.endswith("up.weight"):
                p.normal_(0, 0.04)
    seq = sequence(ROW, tok)
    full_tokens, full_kl = scores(model, seq, route, target_modes=None, reference=bool(kl))
    modes = seq.modes[seq.prompt_length - 1 : -1]
    primary_modes = SUPERVISE_MODES[supervise]
    primary = torch.tensor([m in primary_modes for m in modes])
    ref_loss = -full_tokens[primary].mean()
    if replay > 0 or kl > 0:
        penalty = kl * full_kl - replay * full_tokens
        for mode in (Mode.THINK, Mode.PROSE, Mode.TECHNICAL):
            if mode in primary_modes:
                continue
            if mode == Mode.THINK and route in {Route.PROSE, Route.ANSWER}:
                continue
            mask = torch.tensor([m == mode for m in modes])
            if mask.any():
                ref_loss = ref_loss + penalty[mask].mean()
    ref_loss.backward()
    ref_grads = {
        k: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
        for k, p in model.weights().items()
    }
    model.zero_grad(set_to_none=True)
    actual_loss = Recipe(supervise=supervise, replay=replay, kl=kl).loss(model, tok, ROW, route)
    torch.testing.assert_close(actual_loss, ref_loss, atol=1e-6, rtol=1e-5)
    actual_loss.backward()
    for k, p in model.weights().items():
        actual_g = p.grad if p.grad is not None else torch.zeros_like(p)
        torch.testing.assert_close(actual_g, ref_grads[k], atol=1e-6, rtol=1e-4)


def test_repetition_loop_detector() -> None:
    from chained_transformer.generate import has_repetition_loop

    assert not has_repetition_loop([1, 2, 3] * 20)
    assert has_repetition_loop([1, 2, 3, 4] * 32)
    assert has_repetition_loop(list(range(200)) + list(range(32)) * 4)
    assert not has_repetition_loop(list(range(200)))


def test_fit_max_tokens_and_schedule() -> None:
    from chained_transformer.train import fit, schedule_scale

    assert schedule_scale(0, 10, 0.2, True) == pytest.approx(0.5)
    assert schedule_scale(1, 10, 0.2, True) == pytest.approx(1.0)
    assert schedule_scale(9, 10, 0.2, True) < 0.1
    model, tok = load("tiny", 4, "mlp", 5, "cpu")
    train = [r for r in ROWS if r.split == "train"]
    dev = [r for r in ROWS if r.split == "dev"]
    with pytest.raises(ValueError, match="exceeds max_tokens"):
        fit(model, tok, Recipe("prose"), Route.PROSE, train, dev, 1, 1e-3, 1, 0, max_tokens=10)
