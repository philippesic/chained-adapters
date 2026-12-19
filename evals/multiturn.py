from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chained_transformer.data import user_turn
from chained_transformer.generate import Session, complete_batch
from chained_transformer.model import ChainedModel, Route
from chained_transformer.runtime import attach_run, load_base, read_manifest, snapshot
from evals.persona import score_response_persona


@dataclass(frozen=True)
class TurnResult:
    turn: int
    prompt: str
    response: str
    stop: str
    finished: bool
    active: dict[str, int]
    persona_metrics: dict[str, Any]


@dataclass(frozen=True)
class ConversationSpec:
    conv_id: str
    turns: tuple[str, str, str, str]
    domain: str


def build_conversations(count: int = 32) -> list[ConversationSpec]:
    templates = [
        (
            "python_dict",
            (
                "Explain in 2 to 3 sentences what a hash table collision is and how chaining "
                "handles it.",
                "Now write a short Python function `group_anagrams(words)` in a ```python block, "
                "with 2 sentences before and 2 sentences after.",
                "What if the input list contains uppercase letters or empty strings? Explain in "
                "2 sentences and show an updated ```python snippet.",
                "Quick final check: drop any persona if you want, just summarize the time "
                "complexity in 2 sentences.",
            ),
        ),
        (
            "recursion",
            (
                "Explain in 2 to 3 sentences why recursion needs a base case.",
                "Write a Python function `flatten(nested)` in a ```python block that flattens "
                "arbitrarily nested lists of integers, with a brief explanation before and after.",
                "Wait—what if a list is nested 2,000 levels deep in Python? Explain the issue "
                "and give an iterative ```python version.",
                "Summarize the tradeoff between the recursive and iterative versions in 2 "
                "sentences.",
            ),
        ),
        (
            "math_prob",
            (
                "Explain the difference between mean and median in 2 to 3 sentences with a quick "
                "example.",
                "A bag has 4 red balls and 6 blue balls. You draw 2 without replacement. Reason "
                "carefully and give the exact probability both are red inside \\boxed{}.",
                "Now suppose we draw 2 *with* replacement instead. Give the new exact probability "
                "inside \\boxed{} and compare the two in 1 to 2 sentences.",
                "Give a 2-sentence rule of thumb for when replacement changes the answer "
                "noticeably.",
            ),
        ),
        (
            "sorting",
            (
                "Explain what a stable sorting algorithm means in 2 to 3 sentences.",
                "Write a Python function `top_k_frequent(nums, k)` in a ```python block returning "
                "the k most frequent numbers, with a short explanation before and after.",
                "How would you break ties deterministically by smaller value first? Explain "
                "briefly and show the adjusted ```python code.",
                "Wrap up in 2 sentences comparing sorting vs using a heap here.",
            ),
        ),
        (
            "git_ops",
            (
                "Explain the practical difference between `git merge` and `git rebase` in 2 to 3 "
                "sentences.",
                "Write a Python function `parse_semver(s)` in a ```python block that parses "
                "`'1.2.3'` into `(1, 2, 3)` and raises `ValueError` on invalid input, with prose "
                "before and after.",
                "Extend it in a ```python block to reject leading zeros like `'01.2.3'`, and "
                "explain why.",
                "Give a 2-sentence checklist for validating version strings safely.",
            ),
        ),
        (
            "sql_perf",
            (
                "Explain in 2 to 3 sentences why a B-tree database index speeds up range queries.",
                "Write a Python function `binary_search_left(arr, target)` in a ```python block "
                "returning the leftmost insertion index, with prose before and after.",
                "Trace `binary_search_left([1, 2, 2, 5], 2)` step by step in 2 to 3 sentences.",
                "In 2 sentences, state when binary search beats a hash set.",
            ),
        ),
        (
            "floating_point",
            (
                "Explain in 2 to 3 sentences why `0.1 + 0.2 != 0.3` in IEEE 754 floating point.",
                "Write a Python function `almost_equal(a, b, rel_tol=1e-9, abs_tol=1e-12)` in a "
                "```python block, with prose before and after.",
                "What fails if `a` or `b` is `NaN` or `inf`? Explain and fix it in a ```python "
                "snippet.",
                "Summarize when to use `Decimal` instead of `float` in 2 sentences.",
            ),
        ),
        (
            "caching",
            (
                "Explain how an LRU cache decides which entry to evict in 2 to 3 sentences.",
                "Write a Python function `memoize_fib(n)` in a ```python block using a dictionary "
                "cache, with prose before and after.",
                "Modify it in a ```python snippet to reject negative `n` with `ValueError`, and "
                "explain why.",
                "In 2 sentences, explain when memoization can hurt memory usage.",
            ),
        ),
    ]
    specs: list[ConversationSpec] = []
    for idx in range(count):
        domain, turns = templates[idx % len(templates)]
        suffix = "" if idx < len(templates) else f" (Variant {idx // len(templates) + 1})"
        adjusted = (turns[0] + suffix, turns[1], turns[2], turns[3])
        specs.append(ConversationSpec(f"mt-{idx:02d}-{domain}", adjusted, domain))
    return specs


def render_history_prompt(
    history: list[tuple[str, str]],
    next_prompt: str,
    system: str | None,
    *,
    strip_think: bool = True,
) -> str:
    parts: list[str] = []
    if system:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
    for user_msg, assistant_msg in history:
        visible = assistant_msg.partition("</think>")[2].lstrip() if strip_think else assistant_msg
        parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{visible}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{next_prompt}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def run_multiturn(
    model: ChainedModel,
    tok: Any,
    route: Route,
    specs: list[ConversationSpec],
    persona: str,
    *,
    system: str | None = None,
    limit: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 0,
    mode: str = "persistent",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for c_idx, spec in enumerate(specs):
        turn_results: list[TurnResult] = []
        if mode == "persistent":
            session = Session(model, tok, route)
            for t_idx, prompt in enumerate(spec.turns):
                prefix = user_turn(prompt, system) if t_idx == 0 else "\n" + user_turn(prompt, None)
                before_active = dict(session.active)
                response, finished = session.complete(
                    prefix,
                    limit,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed + c_idx * 10 + t_idx,
                    loop_stop=True,
                )
                delta_active = {
                    k: session.active.get(k, 0) - before_active.get(k, 0) for k in session.active
                }
                turn_results.append(
                    TurnResult(
                        turn=t_idx + 1,
                        prompt=prompt,
                        response=response,
                        stop=session.stop,
                        finished=finished,
                        active=delta_active,
                        persona_metrics=score_response_persona(persona, response),
                    )
                )
                if not finished:
                    break
        elif mode == "rerendered":
            continue
        else:
            raise ValueError(f"unknown multiturn mode: {mode}")
        records.append(
            {
                "conv_id": spec.conv_id,
                "domain": spec.domain,
                "mode": mode,
                "route": route.value,
                "turns": [asdict(t) for t in turn_results],
            }
        )
    if mode == "rerendered":
        for start in range(0, len(specs), 4):
            chunk = specs[start : start + 4]
            histories: list[list[tuple[str, str]]] = [[] for _ in chunk]
            turn_lists: list[list[TurnResult]] = [[] for _ in chunk]
            alive = [True for _ in chunk]
            for t_idx in range(4):
                active_idx = [j for j, ok in enumerate(alive) if ok]
                if not active_idx:
                    break
                prefixes = [
                    render_history_prompt(
                        histories[j], chunk[j].turns[t_idx], system, strip_think=True
                    )
                    for j in active_idx
                ]
                comps = complete_batch(
                    model,
                    tok,
                    route,
                    prefixes,
                    limit,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed + (start + t_idx) * 10,
                    loop_stop=True,
                )
                for j, comp in zip(active_idx, comps, strict=True):
                    prompt = chunk[j].turns[t_idx]
                    finished = comp.stop == "turn_end"
                    turn_lists[j].append(
                        TurnResult(
                            turn=t_idx + 1,
                            prompt=prompt,
                            response=comp.response,
                            stop=comp.stop,
                            finished=finished,
                            active=dict(comp.active),
                            persona_metrics=score_response_persona(persona, comp.response),
                        )
                    )
                    histories[j].append((prompt, comp.response))
                    if not finished:
                        alive[j] = False
            for spec, t_res in zip(chunk, turn_lists, strict=True):
                records.append(
                    {
                        "conv_id": spec.conv_id,
                        "domain": spec.domain,
                        "mode": mode,
                        "route": route.value,
                        "turns": [asdict(t) for t in t_res],
                    }
                )
    return records


def load_model_for_multiturn(
    *,
    base: str | None,
    adapter: Path | None,
    route: str | None,
    device: str,
    thinker: Path | None = None,
    writer: Path | None = None,
) -> tuple[ChainedModel, Any, Route]:
    if thinker is not None or writer is not None:
        if thinker is None or writer is None:
            raise ValueError("pass thinker and writer together")
        think_info = read_manifest(thinker)
        writer_info = read_manifest(writer)
        if think_info["model_snapshot"] != writer_info["model_snapshot"]:
            raise ValueError("thinker and writer must share the same model snapshot")
        model, tok = load_base(
            str(think_info["model_snapshot"]), int(think_info["settings"]["seed"]), device
        )
        attach_run(model, thinker, "think")
        attach_run(model, writer, "writer")
        return model.eval(), tok, Route.COMPOSE
    if adapter is not None:
        info = read_manifest(adapter)
        cfg = info["settings"]
        resolved_route = Route(route or cfg["route"])
        model, tok = load_base(str(info["model_snapshot"]), int(cfg["seed"]), device)
        attach_run(model, adapter, "adapter")
        return model.eval(), tok, resolved_route
    if base is None:
        raise ValueError("need --base or --adapter")
    model, tok = load_base(snapshot(base), 0, device)
    return model.eval(), tok, Route.BASE


def summarize_multiturn(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_turn: dict[int, list[dict[str, Any]]] = {}
    for rec in records:
        for t in rec["turns"]:
            by_turn.setdefault(int(t["turn"]), []).append(t)
    summary: dict[str, Any] = {"conversations": len(records), "turns": {}}
    for turn, items in sorted(by_turn.items()):
        finished = [x for x in items if x["finished"]]
        summary["turns"][str(turn)] = {
            "count": len(items),
            "finished_rate": len(finished) / max(1, len(items)),
            "mean_prose_adherence": sum(x["persona_metrics"]["prose_adherence"] for x in items)
            / max(1, len(items)),
            "mean_think_adherence": sum(x["persona_metrics"]["think_adherence"] for x in items)
            / max(1, len(items)),
            "mean_prose_words": sum(x["persona_metrics"]["prose_words"] for x in items)
            / max(1, len(items)),
        }
    return summary


def save_multiturn(records: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    summary = summarize_multiturn(records)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
