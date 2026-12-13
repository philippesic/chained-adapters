from __future__ import annotations

from evals.mixed_code import (
    format_debug_fix_explain,
    format_explain_code_explain,
    format_multiblock,
    score_tasks,
)
from evals.multiturn import build_conversations, render_history_prompt
from evals.persona import ifeval_conflicts, score_persona, score_response_persona, split_response
from evals.types import Problem


def test_persona_scorers_separate_voices_and_leakage() -> None:
    neutral = (
        "<think>\nLet us analyze the algorithm carefully using dynamic programming.\n</think>\n\n"
        "Here is a straightforward Python implementation that computes the sum in linear time.\n"
        "```python\n# Compute total\ndef add(a, b):\n    return a + b\n```\n"
        "In summary, this code runs in O(1) time and O(1) auxiliary space."
    )
    toddler = (
        "<think>\nLet us analyze the algorithm carefully.\n</think>\n\n"
        "Look! We gonna add two big numbers real fast! Easy-peasy, yay!\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "Tada! All done! Super fast and super fun!"
    )
    genz = (
        "<think>\nLet us analyze the algorithm carefully.\n</think>\n\n"
        "ngl this problem is lowkey easy, bro we literally just add them rn, bet.\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "no cap that runs in O(1), valid and fire solution fr."
    )
    terse = (
        "<think>\nLet us analyze the algorithm carefully.\n</think>\n\n"
        "Direct sum.\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "O(1) time, O(1) space."
    )
    assert score_response_persona("toddler", toddler)["prose_adherence"] > (
        score_response_persona("toddler", neutral)["prose_adherence"] + 0.3
    )
    assert score_response_persona("genz", genz)["prose_adherence"] > (
        score_response_persona("genz", neutral)["prose_adherence"] + 0.4
    )
    assert score_response_persona("ultra-terse", terse)["prose_adherence"] > (
        score_response_persona("ultra-terse", neutral)["prose_adherence"] + 0.15
    )
    assert (
        score_response_persona("toddler", toddler)["think_adherence"]
        < (score_response_persona("toddler", toddler)["prose_adherence"])
    )
    spam_genz = "bro bro bro bro bro bro bro bro"
    assert score_persona("genz", spam_genz)["repetition_penalty"] > 0.2
    spans = split_response(toddler)
    assert spans.handoffs == 2
    assert "Easy-peasy" in spans.prose_before_code
    assert "Tada" in spans.prose_after_code


def test_ifeval_conflict_detection() -> None:
    long_meta = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"relation": "at least", "num_words": 200}],
    }
    short_meta = {
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{}],
    }
    assert ifeval_conflicts("ultra-terse", long_meta)
    assert not ifeval_conflicts("ultra-terse", short_meta)
    assert not ifeval_conflicts("genz", long_meta)


def test_mixed_code_grader_requires_code_and_prose() -> None:
    p = Problem(
        benchmark="mixed_code",
        task_id="mc-1",
        prompt=format_explain_code_explain("Add two numbers.", "def add(a, b):\n    pass", "add"),
        meta={
            "entry_point": "add",
            "template": "explain_code_explain",
            "imports": [],
            "accept": ["assert add(1, 2) == 3"],
            "verify": ["assert add(-1, 1) == 0"],
        },
    )
    good = (
        "<think>\nSimple addition.\n</think>\n\n"
        "We add the two input integers directly and return the result immediately.\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "This runs in constant time and handles negative numbers cleanly without extra memory."
    )
    code_only = "<think>\nSimple.\n</think>\n\n```python\ndef add(a, b):\n    return a + b\n```"
    wrong_code = (
        "<think>\nSimple.\n</think>\n\n"
        "We add the two numbers together cleanly right here.\n"
        "```python\ndef add(a, b):\n    return a - b\n```\n"
        "Constant time and space complexity overall."
    )
    s_good = score_tasks([p], {"mc-1": good}, workers=1)[0]
    s_only = score_tasks([p], {"mc-1": code_only}, workers=1)[0]
    s_wrong = score_tasks([p], {"mc-1": wrong_code}, workers=1)[0]
    assert s_good.passed and s_good.detail["handoffs"] == 2
    assert not s_only.passed and s_only.detail["code_passed"] and not s_only.detail["structure_ok"]
    assert not s_wrong.passed and not s_wrong.detail["code_passed"]
    assert "Buggy code" in format_debug_fix_explain("desc", "def f(): pass", "f")
    assert "five-part" in format_multiblock("desc", "def f(): pass", "f")


def test_multiturn_templates_and_rendering() -> None:
    convs = build_conversations(8)
    assert len(convs) == 8
    assert all(len(c.turns) == 4 for c in convs)
    prompt = render_history_prompt([("hi", "<think>secret</think>\nhello")], "next?", "sys")
    assert "secret" not in prompt and "hello" in prompt and "next?" in prompt


def test_protect_and_restore_answer_roundtrip() -> None:
    from tools.build_phase1_data import protect_answer, restore_answer

    original = (
        "Here is code using `x_val` and a link https://example.com/a:\n"
        "```python\ndef f(x):\n    return x * 2\n```\n"
        "The value is $x + 1$ so the answer is \\boxed{\\frac{3}{2}}."
    )
    masked, placeholders = protect_answer(original, protect_math=True)
    assert "```python" not in masked and "\\boxed" not in masked and "`x_val`" not in masked
    assert "https://example.com/a:" in placeholders[1] or "https://example.com/a" in placeholders[1]
    assert len(placeholders) == 5
    rewritten = masked.replace("Here is code using", "Look! Code using")
    restored = restore_answer(rewritten, placeholders)
    assert restored is not None
    assert "```python\ndef f(x):\n    return x * 2\n```" in restored
    assert "\\boxed{\\frac{3}{2}}" in restored
    assert restore_answer(masked.replace("<<<P1>>>", ""), placeholders) is None
    swapped = (
        masked.replace("<<<P0>>>", "<<<TMP>>>")
        .replace("<<<P1>>>", "<<<P0>>>")
        .replace("<<<TMP>>>", "<<<P1>>>")
    )
    assert restore_answer(swapped, placeholders) is None


def test_procedural_math_diversity_and_answers() -> None:
    from tools.procedural_math import generate_procedural_math

    items = generate_procedural_math(60, seed=101)
    assert len(items) == 60
    assert len({x["family"] for x in items}) >= 7
    assert len({x["prompt"] for x in items}) == 60
    assert all("\\boxed" in x["prompt"] and x["answer"] for x in items)


def test_judge_and_bootstrap_helpers(tmp_path: object) -> None:
    from pathlib import Path

    from tools.judge_phase1 import _parse_judge_json, build_pareto_html, paired_bootstrap_ci
    from tools.run_phase1 import _resolve_condition

    parsed = _parse_judge_json('Result: {"adherence": 4, "leakage": 1, "faithfulness": 5}')
    assert parsed == {"adherence": 4, "leakage": 1, "faithfulness": 5}
    assert _parse_judge_json('{"adherence": 6, "leakage": 1, "faithfulness": 5}') is None

    ci = paired_bootstrap_ci({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 0.0, "b": 0.0, "c": 0.0})
    assert ci["diff"] == 1.0 and ci["ci_lo"] == 1.0 and ci["ci_hi"] == 1.0

    out_html = Path(str(tmp_path)) / "report.html"
    build_pareto_html(
        {
            "base": {
                "mixed_code_32": {"prose_adherence": 0.1, "joint_pass": 0.8},
                "math500_32": {"pass": 0.7},
                "persona_32": {"prose_adherence": 0.1},
            },
            "prose_3e4": {
                "mixed_code_32": {"prose_adherence": 0.8, "joint_pass": 0.78},
                "math500_32": {"pass": 0.7},
                "persona_32": {"prose_adherence": 0.82},
            },
            "prose_3e4__as_always": {
                "mixed_code_32": {"prose_adherence": 0.75, "joint_pass": 0.6},
                "math500_32": {"pass": 0.55},
                "persona_32": {"prose_adherence": 0.78},
            },
        },
        {},
        {},
        "toddler",
        out_html,
    )
    text = out_html.read_text(encoding="utf-8")
    assert "<svg" in text and "prose_3e4__as_always" in text

    runs_dir = Path(str(tmp_path)) / "runs"
    c1 = _resolve_condition("prose_3e4__as_answer", "toddler", runs_dir, "/base")
    assert c1["route"] == "answer" and c1["adapter"] == runs_dir / "prose_3e4"
    c2 = _resolve_condition("prompted", "genz", runs_dir, "/base")
    assert c2["base"] == "/base" and c2["system"] is not None
