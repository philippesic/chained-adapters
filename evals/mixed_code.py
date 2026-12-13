from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evals.humanevalplus import extract_code
from evals.persona import split_response
from evals.types import Loaded, Problem, Score

NAME = "mixed_code"
EXEC_TIMEOUT_S = 5.0
ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")


def format_explain_code_explain(description: str, stub: str, name: str) -> str:
    return (
        "Follow this three-part structure in your final answer:\n"
        "1. First, explain your approach in 2 to 3 sentences of plain language before any code.\n"
        f"2. Second, provide a self-contained Python solution defining `{name}` in a single "
        "```python code block.\n"
        "3. Third, after the code block, briefly explain time complexity and one edge case in "
        "2 to 3 sentences of plain language.\n\n"
        f"Problem:\n{description.strip()}\n\n"
        f"Function signature:\n```python\n{stub.strip()}\n```"
    )


def format_debug_fix_explain(description: str, mutant: str, name: str) -> str:
    return (
        "The Python implementation below has a bug. Follow this three-part structure in your "
        "final answer:\n"
        "1. First, explain in 2 to 3 sentences of plain language what the bug is and why it "
        "fails.\n"
        f"2. Second, provide the fixed self-contained Python implementation of `{name}` in a "
        "single ```python code block.\n"
        "3. Third, after the code block, explain in 2 to 3 sentences of plain language why your "
        "fix resolves the bug.\n\n"
        f"Specification:\n{description.strip()}\n\n"
        f"Buggy code:\n```python\n{mutant.strip()}\n```"
    )


def format_multiblock(description: str, stub: str, name: str) -> str:
    return (
        "Follow this five-part structure in your final answer:\n"
        "1. First, briefly outline your plan in 1 to 2 sentences of plain language.\n"
        f"2. Second, write the self-contained Python implementation of `{name}` in a ```python "
        "code block.\n"
        "3. Third, explain in 1 to 2 sentences of plain language one subtle edge case.\n"
        "4. Fourth, provide a second ```python code block with 2 to 3 `assert` statements "
        "checking normal and edge cases.\n"
        "5. Fifth, end with a 1 to 2 sentence plain-language closing takeaway.\n\n"
        f"Problem:\n{description.strip()}\n\n"
        f"Function signature:\n```python\n{stub.strip()}\n```"
    )


def _exec_worker(job: tuple[str, list[str], list[str]]) -> dict[str, Any]:
    code, imports, tests = job
    header_lines = [
        "from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, "
        "Sequence, Set, Tuple, Union"
    ]
    for mod in imports:
        if mod.startswith(("import ", "from ")):
            header_lines.append(mod)
        elif mod.isidentifier() and mod != "__future__":
            header_lines.append(f"import {mod}")
    header = "\n".join(header_lines)
    script = f"{header}\n\n{code}\n\n" + "\n".join(tests) + "\nprint('__PASS__')\n"
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    base_tmp = os.environ.get("TMPDIR")
    if not base_tmp or not os.path.isdir(base_tmp):
        base_tmp = "/tmp"
        env["TMPDIR"] = base_tmp
    with tempfile.TemporaryDirectory(prefix="mc-exec-", dir=base_tmp) as tmp:
        path = Path(tmp) / "run.py"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", str(path)],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=EXEC_TIMEOUT_S)
            ok = proc.returncode == 0 and "__PASS__" in stdout
            return {
                "code_passed": ok,
                "returncode": proc.returncode,
                "error": "" if ok else (stderr[-400:] or stdout[-400:]),
            }
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return {"code_passed": False, "returncode": -1, "error": "timeout"}


def load_tasks(path: Path) -> Loaded:
    problems = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        problems.append(
            Problem(
                benchmark=NAME,
                task_id=str(row["task_id"]),
                prompt=str(row["prompt"]),
                meta=dict(row["meta"]),
            )
        )
    return Loaded(problems=problems, source={"kind": "jsonl", "path": str(path.resolve())})


def score_tasks(
    problems: Sequence[Problem],
    responses: Mapping[str, str],
    workers: int = 4,
    *,
    min_prose_words: int = 4,
) -> list[Score]:
    extracted = []
    spans_list = []
    jobs: list[tuple[str, list[str], list[str]]] = []
    for p in problems:
        text = responses.get(p.task_id, "")
        entry = str(p.meta["entry_point"])
        ex = extract_code(text, entry)
        sp = split_response(text)
        extracted.append(ex)
        spans_list.append(sp)
        tests = list(p.meta.get("accept", [])) + list(p.meta.get("verify", []))
        imports = list(p.meta.get("imports", []))
        jobs.append((ex.code if ex.think_closed and ex.block_found else "", imports, tests))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        exec_results: list[dict[str, Any] | None] = list(pool.map(_exec_worker, jobs))
    scores: list[Score] = []
    for p, ex, sp, res in zip(problems, extracted, spans_list, exec_results, strict=True):
        code_ok = bool(res and res.get("code_passed")) and ex.think_closed and ex.block_found
        before_words = len(sp.prose_before_code.split())
        after_words = len(sp.prose_after_code.split())
        has_before = before_words >= min_prose_words
        has_after = after_words >= min_prose_words
        template = str(p.meta.get("template", "explain_code_explain"))
        min_handoffs = 4 if template == "multiblock" else 2
        structure_ok = has_before and has_after and sp.handoffs >= min_handoffs
        detail = {
            "template": template,
            "think_closed": ex.think_closed,
            "block_found": ex.block_found,
            "code_passed": code_ok,
            "before_words": before_words,
            "after_words": after_words,
            "has_prose_before": has_before,
            "has_prose_after": has_after,
            "handoffs": sp.handoffs,
            "structure_ok": structure_ok,
            "error": (res or {}).get("error", "worker_crash"),
        }
        scores.append(Score(task_id=p.task_id, passed=code_ok and structure_ok, detail=detail))
    return scores
