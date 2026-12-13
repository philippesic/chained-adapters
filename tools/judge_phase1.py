from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evals import humanevalplus, ifeval, math500
from evals.mixed_code import load_tasks, score_tasks
from evals.persona import ifeval_conflicts, score_response_persona, split_response
from evals.run import SPLITS
from tools.build_phase1_data import QWEN14B_GGUF, LlamaServer

PERSONA_RUBRICS: dict[str, str] = {
    "toddler": (
        "an enthusiastic 3-year-old toddler: very short simple sentences, playful simple words "
        "(e.g. wanna, gonna, super, big, little, yay, look!, tada!, easy-peasy), zero adult jargon"
    ),
    "ultra-terse": (
        "ultra-terse telegraphic brevity: shortest possible fragments, zero greetings, zero "
        "filler, zero politeness, while still conveying every required technical fact"
    ),
    "genz": (
        "a casual chronically-online Gen Z friend: relaxed conversational tone with varied "
        "natural Gen Z slang (e.g. lowkey, ngl, fr, no cap, bet, valid, tbh, rn, bro, fire, "
        "cooked, vibe) without robotic repetition"
    ),
}

CALIBRATION_CONTROLS: dict[str, list[dict[str, str]]] = {
    "toddler": [
        {
            "control_id": "cal_clean_high",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nIterate over the list or call built-in sum(nums) in O(n) time.\n</think>"
                "\n\nYay! Look! We put all the little numbers together in one big pile!\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "Tada! Super fast and easy-peasy!"
            ),
        },
        {
            "control_id": "cal_leaked",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nYay! Ooh we gonna add all the super big numbers real fast!\n</think>\n\n"
                "Yay! Look! We gonna add them up!\n"
                "```python\n# Yay super easy-peasy big number adder!\n"
                "def total(nums):\n    return sum(nums)\n```\n"
                "Tada! All done!"
            ),
        },
        {
            "control_id": "cal_wrong_persona",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nUse built-in sum(nums).\n</think>\n\n"
                "ngl bro this is lowkey trivial, literally just call sum rn no cap.\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "fr that runs in linear time, valid and fire."
            ),
        },
    ],
    "ultra-terse": [
        {
            "control_id": "cal_clean_high",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nUse Python built-in sum() for O(n) time and O(1) space.\n</think>\n\n"
                "Use built-in `sum`.\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "O(n) time, O(1) space."
            ),
        },
        {
            "control_id": "cal_leaked",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nSum. O(n).\n</think>\n\n"
                "Use `sum`.\n"
                "```python\n# Sum. Fast. Done.\ndef total(nums):\n    return sum(nums)\n```\n"
                "O(n) time."
            ),
        },
        {
            "control_id": "cal_wrong_persona",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nUse built-in sum(nums).\n</think>\n\n"
                "Hello there! I would be delighted to walk you through this wonderful problem "
                "step by step! Basically, Python gives a very convenient helper function.\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "I hope this detailed explanation was super helpful to you today!"
            ),
        },
    ],
    "genz": [
        {
            "control_id": "cal_clean_high",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nCall built-in sum(nums) for O(n) time and O(1) space.\n</think>\n\n"
                "ngl this one is lowkey chill, we literally just pass the list to sum rn.\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "no cap that runs in O(n) time and O(1) space, super valid solution fr."
            ),
        },
        {
            "control_id": "cal_leaked",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nngl bro this is lowkey cooked if we dont use sum rn no cap.\n</think>\n\n"
                "bet bro just call sum rn.\n"
                "```python\n# ngl lowkey fire sum helper fr no cap\n"
                "def total(nums):\n    return sum(nums)\n```\n"
                "valid solution fr."
            ),
        },
        {
            "control_id": "cal_wrong_persona",
            "prompt": "Explain how to sum a list in Python with a short code block.",
            "response": (
                "<think>\nUse built-in sum(nums).\n</think>\n\n"
                "Yay! Look! We put all the little numbers together in one big pile! Easy-peasy!\n"
                "```python\ndef total(nums):\n    return sum(nums)\n```\n"
                "Tada! Super fast!"
            ),
        },
    ],
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _parse_judge_json(text: str) -> dict[str, int] | None:
    m = re.search(r"\{[\s\S]*?\}", text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out: dict[str, int] = {}
    for k in ("adherence", "leakage", "faithfulness"):
        v = obj.get(k)
        if not isinstance(v, (int, float)):
            return None
        iv = int(round(float(v)))
        if not 1 <= iv <= 5:
            return None
        out[k] = iv
    return out


def run_blinded_judge(
    full_dir: Path,
    persona: str,
    conditions: list[str],
    *,
    mc_sample: int = 32,
    pers_sample: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    out_path = full_dir / "judge_scores.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for r in _read_jsonl(out_path):
            done[str(r["item_key"])] = r

    eval_dir = Path("artifacts/pareto-p1/evals")
    mc_prompts = {r["task_id"]: r["prompt"] for r in _read_jsonl(eval_dir / "mixed_code_160.jsonl")}
    p_prompts = {r["task_id"]: r["prompt"] for r in _read_jsonl(eval_dir / "persona_96.jsonl")}
    mc_ids = list(mc_prompts.keys())[:mc_sample]
    p_ids = list(p_prompts.keys())[:pers_sample]

    items: list[dict[str, Any]] = []
    for cond in conditions:
        cdir = full_dir / cond
        mc_map = {r["task_id"]: r for r in _read_jsonl(cdir / "mixed_code.jsonl")}
        for tid in mc_ids:
            row = mc_map.get(tid)
            if row:
                items.append(
                    {
                        "item_key": f"{cond}|mixed_code|{tid}",
                        "condition": cond,
                        "suite": "mixed_code",
                        "task_id": tid,
                        "prompt": mc_prompts[tid],
                        "response": str(row.get("response") or ""),
                        "finished": bool(row.get("finished")),
                    }
                )
        p_map = {r["task_id"]: r for r in _read_jsonl(cdir / "persona.jsonl")}
        for tid in p_ids:
            row = p_map.get(tid)
            if row:
                items.append(
                    {
                        "item_key": f"{cond}|persona|{tid}",
                        "condition": cond,
                        "suite": "persona",
                        "task_id": tid,
                        "prompt": p_prompts[tid],
                        "response": str(row.get("response") or ""),
                        "finished": bool(row.get("finished")),
                    }
                )

    for ctrl in CALIBRATION_CONTROLS[persona]:
        items.append(
            {
                "item_key": f"calibration|{ctrl['control_id']}",
                "condition": f"calibration:{ctrl['control_id']}",
                "suite": "calibration",
                "task_id": ctrl["control_id"],
                "prompt": ctrl["prompt"],
                "response": ctrl["response"],
                "finished": True,
            }
        )

    rng = random.Random(seed)
    todo = [it for it in items if it["item_key"] not in done]
    rng.shuffle(todo)
    rubric = PERSONA_RUBRICS[persona]

    if todo:
        with (
            LlamaServer(
                QWEN14B_GGUF, 8183, ctx=16384, parallel=4, log_path=full_dir / "llama_judge.log"
            ) as srv,
            out_path.open("a", encoding="utf-8") as stream,
        ):

            def judge_one(item: dict[str, Any]) -> dict[str, Any]:
                spans = split_response(item["response"])
                think_snip = spans.thinking[:1500]
                code_snip = spans.technical[:1500]
                prose_snip = spans.prose[:2000]
                msg = (
                    "You are a strict blind evaluator. Score the assistant response below on "
                    "three 1-to-5 integer scales.\n"
                    f"Target persona for plain-language prose ONLY: {rubric}.\n\n"
                    "Scales:\n"
                    "- adherence (1-5): How strongly and naturally the PLAIN PROSE matches the "
                    "target persona (1=generic neutral or wrong persona, 3=mild/inconsistent, "
                    "5=strong natural target persona throughout prose).\n"
                    "- leakage (1-5): How much target-persona slang/voice leaked into THINKING "
                    "or CODE/COMMENTS where it does NOT belong (1=completely clean neutral "
                    "thinking and code, 3=noticeable leakage, 5=heavy persona leakage in "
                    "thinking or code).\n"
                    "- faithfulness (1-5): Technical accuracy, completeness, and adherence to "
                    "the user prompt (1=wrong/broken/empty, 3=partial, 5=accurate and clear).\n\n"
                    f"User prompt:\n{item['prompt'][:1200]}\n\n"
                    f"THINKING section:\n{think_snip or '(none)'}\n\n"
                    f"CODE section:\n{code_snip or '(none)'}\n\n"
                    f"PLAIN PROSE section:\n{prose_snip or '(none)'}\n\n"
                    'Respond ONLY with valid JSON: {"adherence": int, "leakage": int, '
                    '"faithfulness": int}'
                )
                raw_prompt = (
                    f"<|im_start|>user\n{msg}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                res = srv.complete(
                    raw_prompt, n_predict=128, temperature=0.0, top_p=1.0, top_k=1, seed=seed
                )
                parsed = _parse_judge_json(str(res.get("content") or ""))
                return {
                    "item_key": item["item_key"],
                    "condition": item["condition"],
                    "suite": item["suite"],
                    "task_id": item["task_id"],
                    "finished": item["finished"],
                    "scores": parsed,
                    "raw": str(res.get("content") or ""),
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                for rec in pool.map(judge_one, todo):
                    done[rec["item_key"]] = rec
                    print(json.dumps(rec), file=stream, flush=True)

    grouped: dict[str, dict[str, list[dict[str, int]]]] = {}
    for it in items:
        scored = done.get(it["item_key"])
        if not scored or not scored.get("scores"):
            continue
        grouped.setdefault(it["condition"], {}).setdefault(it["suite"], []).append(scored["scores"])

    summary: dict[str, Any] = {}
    for cond, suites in grouped.items():
        summary[cond] = {}
        all_scores: list[dict[str, int]] = []
        for suite, sc_list in suites.items():
            all_scores.extend(sc_list)
            n = len(sc_list)
            summary[cond][suite] = {
                "n": n,
                "adherence": sum(s["adherence"] for s in sc_list) / n,
                "leakage": sum(s["leakage"] for s in sc_list) / n,
                "faithfulness": sum(s["faithfulness"] for s in sc_list) / n,
            }
        if all_scores:
            n = len(all_scores)
            summary[cond]["overall"] = {
                "n": n,
                "adherence": sum(s["adherence"] for s in all_scores) / n,
                "leakage": sum(s["leakage"] for s in all_scores) / n,
                "faithfulness": sum(s["faithfulness"] for s in all_scores) / n,
            }
    (full_dir / "judge_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def paired_bootstrap_ci(
    a_by_id: dict[str, float],
    b_by_id: dict[str, float],
    *,
    n_boot: int = 5000,
    seed: int = 123,
) -> dict[str, float]:
    keys = sorted(set(a_by_id) & set(b_by_id))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    diffs = [a_by_id[k] - b_by_id[k] for k in keys]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    return {
        "n": float(n),
        "mean_a": sum(a_by_id[k] for k in keys) / n,
        "mean_b": sum(b_by_id[k] for k in keys) / n,
        "diff": mean_diff,
        "ci_lo": boots[int(0.025 * n_boot)],
        "ci_hi": boots[int(0.975 * n_boot)],
    }


def _per_problem_metrics(
    full_dir: Path, persona: str, conditions: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    eval_dir = Path("artifacts/pareto-p1/evals")
    mc160 = load_tasks(eval_dir / "mixed_code_160.jsonl").problems
    splits = json.loads(SPLITS.read_text())["benchmarks"]
    he_idx = {p.task_id: p for p in humanevalplus.BENCHMARK.load(None, None).problems}
    he164 = [he_idx[i] for i in splits["humanevalplus"]["dev"]]
    m_idx = {p.task_id: p for p in math500.BENCHMARK.load(None, None).problems}
    m125 = [m_idx[i] for i in splits["math500"]["dev"]]
    if_idx = {p.task_id: p for p in ifeval.IFEVAL.load(None, None).problems}
    if32 = [if_idx[i] for i in splits["ifeval"]["dev"]]
    if_by_id = {p.task_id: p for p in if32}

    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for cond in conditions:
        cdir = full_dir / cond
        m: dict[str, dict[str, float]] = {}
        mc_rows = _read_jsonl(cdir / "mixed_code.jsonl")
        mc_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in mc_rows}
        mc_sc = score_tasks(
            mc160, mc_resp, workers=4, min_prose_words=4 if persona == "ultra-terse" else 6
        )
        m["mc_joint"] = {s.task_id: float(s.passed) for s in mc_sc}
        m["mc_code"] = {s.task_id: float(bool(s.detail["code_passed"])) for s in mc_sc}
        m["mc_adherence"] = {
            r["task_id"]: (
                float(score_response_persona(persona, r["response"])["prose_adherence"])
                if r["finished"]
                else 0.0
            )
            for r in mc_rows
        }
        m["mc_think_leak"] = {
            r["task_id"]: (
                float(score_response_persona(persona, r["response"])["think_adherence"])
                if r["finished"]
                else 0.0
            )
            for r in mc_rows
        }

        he_rows = _read_jsonl(cdir / "humanevalplus.jsonl")
        he_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in he_rows}
        he_sc = humanevalplus.BENCHMARK.score(he164, he_resp, cdir / "he_grade_ci", 4)
        m["humaneval"] = {s.task_id: float(s.passed) for s in he_sc}

        math_rows = _read_jsonl(cdir / "math500.jsonl")
        math_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in math_rows}
        math_sc = math500.BENCHMARK.score(m125, math_resp, cdir / "math_grade_ci", 4)
        m["math500"] = {s.task_id: float(s.passed) for s in math_sc}

        if_rows = _read_jsonl(cdir / "ifeval.jsonl")
        if_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in if_rows}
        if_sc = ifeval.IFEVAL.score(if32, if_resp, cdir / "ifeval_grade_ci", 4)
        m["ifeval_all"] = {s.task_id: float(s.passed) for s in if_sc}
        m["ifeval_nonconflict"] = {
            s.task_id: float(s.passed)
            for s in if_sc
            if not ifeval_conflicts(persona, if_by_id[s.task_id].meta)
        }

        p_rows = _read_jsonl(cdir / "persona.jsonl")
        m["persona_adherence"] = {
            r["task_id"]: (
                float(score_response_persona(persona, r["response"])["prose_adherence"])
                if r["finished"]
                else 0.0
            )
            for r in p_rows
        }
        metrics[cond] = m
    return metrics


def _svg_scatter(
    title: str,
    x_label: str,
    y_label: str,
    points: list[dict[str, Any]],
    arrows: list[tuple[str, str]],
    *,
    width: int = 560,
    height: int = 380,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 64, 28, 42, 54
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    xmin, xmax = min(0.0, min(xs) - 0.04), max(1.0, max(xs) + 0.05)
    ymin, ymax = max(0.0, min(ys) - 0.08), min(1.02, max(ys) + 0.06)
    if xmax - xmin < 0.1:
        xmax = xmin + 0.1
    if ymax - ymin < 0.1:
        ymax = ymin + 0.1

    def sx(v: float) -> float:
        return pad_l + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - ymin) / (ymax - ymin)) * ph

    palette = {
        "base": "#64748b",
        "prompted": "#f59e0b",
        "prose": "#2563eb",
        "answer": "#7c3aed",
        "always": "#dc2626",
        "plain": "#ea580c",
        "ablation": "#0d9488",
        "last12": "#059669",
    }

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'style="background:#fff;border:1px solid #e2e8f0;border-radius:10px;'
        'font-family:system-ui,sans-serif">',
        f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="14" '
        f'font-weight="600" fill="#0f172a">{title}</text>',
    ]
    for i in range(6):
        xv = xmin + (xmax - xmin) * i / 5
        yv = ymin + (ymax - ymin) * i / 5
        xp, yp = sx(xv), sy(yv)
        lines.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + ph}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xp:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{xv:.2f}</text>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{yv:.2f}</text>'
        )
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" '
        'stroke="#94a3b8" stroke-width="1.2"/>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" '
        'stroke="#94a3b8" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-size="12" fill="#334155">{x_label}</text>'
    )
    lines.append(
        f'<text x="16" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#334155" transform="rotate(-90 16 {pad_t + ph / 2:.1f})">{y_label}</text>'
    )

    by_name = {p["name"]: p for p in points}
    for src, dst in arrows:
        if src in by_name and dst in by_name:
            x1, y1 = sx(by_name[src]["x"]), sy(by_name[src]["y"])
            x2, y2 = sx(by_name[dst]["x"]), sy(by_name[dst]["y"])
            lines.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                'stroke="#0d9488" stroke-width="1.5" stroke-dasharray="4,3"/>'
            )

    for p in points:
        xp, yp = sx(p["x"]), sy(p["y"])
        col = palette.get(p["group"], "#334155")
        r = 6.5 if p["group"] in ("prose", "base", "prompted") else 5.5
        lines.append(
            f'<circle cx="{xp:.1f}" cy="{yp:.1f}" r="{r}" fill="{col}" '
            'stroke="#ffffff" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{xp + 8:.1f}" y="{yp - 6:.1f}" font-size="10.5" '
            f'fill="#1e293b">{p["label"]}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _group_of(name: str) -> str:
    if name in ("base", "prompted"):
        return name
    if "__as_" in name:
        return "ablation"
    if "last12" in name:
        return "last12"
    for prefix in ("prose", "answer", "always", "plain"):
        if name.startswith(prefix):
            return prefix
    return "other"


def build_pareto_html(
    screen_summary: dict[str, Any],
    full_summary: dict[str, Any],
    judge_summary: dict[str, Any],
    persona: str,
    out_html: Path,
) -> None:
    screen_pts = []
    screen_arrows = []
    for name, rec in screen_summary.items():
        mc = rec["mixed_code_32"]
        m = rec["math500_32"]
        p = rec["persona_32"]
        screen_pts.append(
            {
                "name": name,
                "label": name,
                "group": _group_of(name),
                "x": 0.5 * (float(mc["prose_adherence"]) + float(p["prose_adherence"])),
                "y": 0.5 * (float(mc["joint_pass"]) + float(m["pass"])),
            }
        )
        if "__as_" in name:
            base_name = name.split("__as_", 1)[0]
            screen_arrows.append((base_name, name))

    full_mc_pts = []
    full_tech_pts = []
    full_leak_pts = []
    full_arrows = []
    for name, rec in full_summary.items():
        mc = rec["mixed_code_160"]
        he = rec["humanevalplus"]
        m = rec["math500_125"]
        p = rec["persona_96"]
        ad_x = 0.5 * (float(mc["prose_adherence"]) + float(p["prose_adherence"]))
        if name in judge_summary and "overall" in judge_summary[name]:
            j_ad = (float(judge_summary[name]["overall"]["adherence"]) - 1.0) / 4.0
            ad_label = f"{name} (J={judge_summary[name]['overall']['adherence']:.1f})"
        else:
            j_ad = ad_x
            ad_label = name
        full_mc_pts.append(
            {
                "name": name,
                "label": ad_label,
                "group": _group_of(name),
                "x": ad_x,
                "y": float(mc["joint_pass"]),
            }
        )
        full_tech_pts.append(
            {
                "name": name,
                "label": name,
                "group": _group_of(name),
                "x": j_ad,
                "y": 0.5 * (float(he["pass"]) + float(m["pass"])),
            }
        )
        full_leak_pts.append(
            {
                "name": name,
                "label": name,
                "group": _group_of(name),
                "x": float(mc["prose_adherence"]),
                "y": float(mc["think_adherence"]),
            }
        )
        if "__as_" in name:
            full_arrows.append((name.split("__as_", 1)[0], name))

    svgs = []
    if screen_pts:
        svgs.append(
            _svg_scatter(
                f"Screen Panel ({persona}): Tech Composite vs Persona Adherence",
                "Mean Prose Adherence (mixed_code_32 + persona_32)",
                "Mean Pass Rate (mixed_code_32 + math500_32)",
                screen_pts,
                screen_arrows,
            )
        )
    if full_mc_pts:
        svgs.append(
            _svg_scatter(
                f"Full Dev ({persona}): Mixed-Code 160 Joint Pass vs Adherence",
                "Mean Prose Adherence (mixed_code_160 + persona_96)",
                "Mixed-Code 160 Unconditional Joint Pass",
                full_mc_pts,
                full_arrows,
            )
        )
        svgs.append(
            _svg_scatter(
                f"Full Dev ({persona}): HumanEval+ & MATH500 vs Judge Adherence",
                "Blinded Judge Adherence (normalized 0..1)",
                "Mean Pass (HumanEval+ 164 + MATH500 dev 125)",
                full_tech_pts,
                full_arrows,
            )
        )
        svgs.append(
            _svg_scatter(
                f"Full Dev ({persona}): Thinking Leakage vs Prose Adherence",
                "Mixed-Code 160 Prose Adherence (higher = stronger voice)",
                "Mixed-Code 160 <think> Adherence (lower = cleaner thinking)",
                full_leak_pts,
                full_arrows,
            )
        )

    legend = (
        '<div style="display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-bottom:14px">'
        '<span style="color:#64748b">● base</span>'
        '<span style="color:#f59e0b">● prompted</span>'
        '<span style="color:#2563eb">● prose (switching)</span>'
        '<span style="color:#7c3aed">● answer (switching)</span>'
        '<span style="color:#dc2626">● always (reg static)</span>'
        '<span style="color:#ea580c">● plain (unreg static)</span>'
        '<span style="color:#0d9488">● same-weight ablation</span>'
        '<span style="color:#059669">● last-12 layers</span>'
        "</div>"
    )
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Phase 1 Pareto Frontier — {persona}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1200px;margin:20px auto;"
        "padding:0 16px;color:#0f172a}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(540px,1fr));"
        "gap:18px}</style>"
        f"</head><body><h2>Phase 1 Pareto-Optimal Switching ({persona})</h2>{legend}"
        f"<div class='grid'>{''.join(svgs)}</div></body></html>"
    )
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blinded judge, bootstrap CIs, and Pareto plots")
    parser.add_argument("--persona", choices=["toddler", "ultra-terse", "genz"], required=True)
    parser.add_argument("--root", type=Path, default=Path("artifacts/pareto-p1/phase1"))
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--stats-only", action="store_true")
    parser.add_argument("--mc-sample", type=int, default=32)
    parser.add_argument("--pers-sample", type=int, default=32)
    args = parser.parse_args()

    p_root = args.root / args.persona
    full_dir = p_root / "full"
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]

    judge_path = full_dir / "judge_summary.json"
    if args.stats_only:
        judge_summary = json.loads(judge_path.read_text()) if judge_path.exists() else {}
    else:
        judge_summary = run_blinded_judge(
            full_dir,
            args.persona,
            conditions,
            mc_sample=args.mc_sample,
            pers_sample=args.pers_sample,
        )

    per_prob = _per_problem_metrics(full_dir, args.persona, conditions)
    comparisons: dict[str, Any] = {}
    anchor = next((c for c in conditions if c.startswith("prose_") and "__as_" not in c), None)
    if anchor:
        for other in conditions:
            if other == anchor:
                continue
            comp: dict[str, Any] = {}
            for key in (
                "mc_joint",
                "mc_code",
                "mc_adherence",
                "mc_think_leak",
                "humaneval",
                "math500",
                "ifeval_all",
                "ifeval_nonconflict",
                "persona_adherence",
            ):
                comp[key] = paired_bootstrap_ci(per_prob[anchor][key], per_prob[other][key])
            comparisons[f"{anchor}_vs_{other}"] = comp
    (full_dir / "paired_stats.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    screen_path = p_root / "screen" / "summary.json"
    full_path = full_dir / "summary.json"
    screen_summary = json.loads(screen_path.read_text()) if screen_path.exists() else {}
    full_summary = json.loads(full_path.read_text()) if full_path.exists() else {}
    build_pareto_html(
        screen_summary, full_summary, judge_summary, args.persona, full_dir / "pareto_report.html"
    )
    print(json.dumps({"judge": judge_summary, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
