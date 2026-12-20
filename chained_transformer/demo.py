from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

import torch

from chained_transformer.data import Tokenizer, user_turn
from chained_transformer.generate import Session
from chained_transformer.model import ROUTE_SLOTS, ChainedModel, Route
from chained_transformer.modes import TURN_CLOSE, TURN_OPEN, Mode
from chained_transformer.runtime import (
    attach_run,
    load_base,
    read_manifest,
    resolve_adapter,
    snapshot,
)

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
MODE_COLORS: dict[Mode, str] = {
    Mode.PROMPT: "\033[90m",
    Mode.THINK: "\033[36m",
    Mode.PROSE: "\033[35m",
    Mode.TECHNICAL: "\033[33m",
}


def _snapshot_key(info: dict[str, object]) -> str:
    rev = info.get("model_revision")
    if isinstance(rev, str) and rev:
        return rev
    return str(info["model_snapshot"])


def resolve_demo_model(
    *,
    base: str | None,
    adapter: str | Path | None,
    thinker: str | Path | None,
    writer: str | Path | None,
    route: str | None,
    device: str | None,
) -> tuple[ChainedModel, Tokenizer, Route, str]:
    if thinker or writer:
        if not (thinker and writer) or adapter or base:
            raise ValueError("pass --thinker and --writer together without --adapter or --base")
        if route and route != Route.COMPOSE.value:
            raise ValueError("composed demo uses route compose")
        think_path = resolve_adapter(thinker)
        writer_path = resolve_adapter(writer)
        think_info = read_manifest(think_path)
        writer_info = read_manifest(writer_path)
        if _snapshot_key(think_info) != _snapshot_key(writer_info):
            raise ValueError("thinker and writer must share the same model snapshot")
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tok = load_base(
            str(think_info["model_snapshot"]),
            int(think_info["settings"]["seed"]),
            resolved_device,
            revision=think_info.get("model_revision"),
            local_files_only=False,
        )
        attach_run(model, think_path, "think")
        attach_run(model, writer_path, "writer")
        return model.eval(), tok, Route.COMPOSE, f"compose ({think_path.name} + {writer_path.name})"
    if adapter:
        if base:
            raise ValueError("do not combine --base with --adapter")
        adapter_path = resolve_adapter(adapter)
        info = read_manifest(adapter_path)
        cfg = info["settings"]
        resolved_route = Route(route or cfg["route"])
        if resolved_route == Route.COMPOSE:
            raise ValueError("use --thinker and --writer for compose")
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, tok = load_base(
            str(info["model_snapshot"]),
            int(cfg["seed"]),
            resolved_device,
            revision=info.get("model_revision"),
            local_files_only=False,
        )
        attach_run(model, adapter_path, "adapter")
        return (
            model.eval(),
            tok,
            resolved_route,
            f"{adapter_path.name} (route={resolved_route.value})",
        )
    if not base:
        raise ValueError("specify --base, --adapter, or both --thinker and --writer")
    if route and route != Route.BASE.value:
        raise ValueError("base-only demo uses route base")
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_base(snapshot(base, local_files_only=False), 0, resolved_device)
    return model.eval(), tok, Route.BASE, f"base ({base})"


def format_badge(mode: Mode, slot: str | None, *, color: bool) -> str:
    label = f"[{mode.value.upper()} · {slot or 'base'}]"
    if not color:
        return f"\n{label}\n"
    code = MODE_COLORS.get(mode, "")
    return f"\n{ANSI_BOLD}{code}{label}{ANSI_RESET}\n"


def stream_turn(
    session: Session,
    prompt: str,
    *,
    system: str | None,
    first_turn: bool,
    limit: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    color: bool,
    out: TextIO,
) -> dict[str, object]:
    if first_turn:
        prefix = user_turn(prompt, system)
    else:
        prefix = f"\n{TURN_OPEN}user\n{prompt}{TURN_CLOSE}\n{TURN_OPEN}assistant\n"
    before_active = dict(session.active)
    mode_counts: dict[str, int] = {}
    handoffs = 0
    last_mode: Mode | None = None
    last_header: tuple[Mode, str | None] | None = None
    chunks: list[str] = []
    for piece, mode, slot in session.stream(
        prefix,
        limit,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        loop_stop=True,
    ):
        chunks.append(piece)
        mode_counts[mode.value] = mode_counts.get(mode.value, 0) + 1
        if last_mode is not None and mode != last_mode:
            handoffs += 1
        header = (mode, slot)
        if header != last_header:
            out.write(format_badge(mode, slot, color=color))
            last_header = header
        if color:
            code = MODE_COLORS.get(mode, "")
            dim = ANSI_DIM if mode == Mode.THINK else ""
            out.write(f"{dim}{code}{piece}{ANSI_RESET}")
        else:
            out.write(piece)
        out.flush()
        last_mode = mode
    delta_active = {
        slot: count - before_active.get(slot, 0)
        for slot, count in session.active.items()
        if count - before_active.get(slot, 0) > 0
    }
    stats: dict[str, object] = {
        "stop": session.stop,
        "handoffs": handoffs,
        "cache_tokens": session.processed,
        "mode_chunks": mode_counts,
        "active": delta_active,
        "route": session.route.value,
        "text": "".join(chunks),
    }
    slot_summary = (
        ", ".join(f"{k}={v}" for k, v in sorted(delta_active.items()))
        if delta_active
        else "none (base only)"
    )
    meta_line = (
        f"\n--- route={session.route.value} | stop={session.stop} | "
        f"handoffs={handoffs} | kv_cache={session.processed} tok | active={slot_summary} ---\n"
    )
    out.write(f"{ANSI_DIM}{meta_line}{ANSI_RESET}" if color else meta_line)
    out.flush()
    return stats


def run_compare(
    model: ChainedModel,
    tok: Tokenizer,
    prompt: str,
    routes: tuple[Route, ...],
    *,
    system: str | None,
    limit: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    color: bool,
    out: TextIO,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for route in routes:
        out.write(f"\n=== Route: {route.value} ({ROUTE_SLOTS[route] or 'base only'}) ===\n")
        session = Session(model, tok, route)
        results.append(
            stream_turn(
                session,
                prompt,
                system=system,
                first_turn=True,
                limit=limit,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                color=color,
                out=out,
            )
        )
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Interactive streaming demo for Chained Transformer specialist switching"
    )
    parser.add_argument("--base")
    parser.add_argument("--adapter")
    parser.add_argument("--thinker")
    parser.add_argument("--writer")
    parser.add_argument("--route", choices=[r.value for r in Route])
    parser.add_argument("--system")
    parser.add_argument("--prompt")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args(argv)

    color = not args.no_color and sys.stdout.isatty()
    model, tok, route, title = resolve_demo_model(
        base=args.base,
        adapter=args.adapter,
        thinker=args.thinker,
        writer=args.writer,
        route=args.route,
        device=args.device,
    )
    sys.stdout.write(f"Loaded {title} on {model.base.device}\n")
    sys.stdout.flush()

    if args.compare:
        if not args.prompt:
            raise SystemExit("--compare requires --prompt")
        if args.adapter is None:
            raise SystemExit("--compare requires --adapter")
        run_compare(
            model,
            tok,
            args.prompt,
            (Route.PROSE, Route.ALWAYS),
            system=args.system,
            limit=args.limit,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            color=color,
            out=sys.stdout,
        )
        return

    session = Session(model, tok, route)
    if args.prompt:
        stream_turn(
            session,
            args.prompt,
            system=args.system,
            first_turn=True,
            limit=args.limit,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            color=color,
            out=sys.stdout,
        )
        return

    sys.stdout.write("Commands: /reset, /route <prose|answer|always|think|base>, /stats, /quit\n")
    first_turn = True
    turn_idx = 0
    while True:
        try:
            line = input("\nyou> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line in {"/quit", "/exit"}:
            break
        if line == "/reset":
            session = Session(model, tok, route)
            first_turn = True
            sys.stdout.write("Session cache cleared.\n")
            continue
        if line == "/stats":
            sys.stdout.write(
                f"route={session.route.value} kv_cache={session.processed} "
                f"active={session.active}\n"
            )
            continue
        if line.startswith("/route "):
            new_route = Route(line.split(None, 1)[1].strip())
            if new_route == Route.COMPOSE and "think" not in model.adapter_counts:
                sys.stdout.write("Cannot switch to compose without --thinker and --writer.\n")
                continue
            route = new_route
            session = Session(model, tok, route)
            first_turn = True
            sys.stdout.write(f"Switched to route={route.value} (fresh KV cache).\n")
            continue
        stream_turn(
            session,
            line,
            system=args.system,
            first_turn=first_turn,
            limit=args.limit,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed + turn_idx,
            color=color,
            out=sys.stdout,
        )
        first_turn = False
        turn_idx += 1


if __name__ == "__main__":
    main()
