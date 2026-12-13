from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from chained_transformer.data import Example, Sequence, Tokenizer, sequence
from chained_transformer.model import ChainedModel, Route
from chained_transformer.modes import Mode

SUPERVISE_MODES: dict[str, frozenset[Mode]] = {
    "prose": frozenset({Mode.PROSE}),
    "answer": frozenset({Mode.PROSE, Mode.TECHNICAL}),
    "think": frozenset({Mode.THINK}),
}

TRAINABLE_ROUTES = frozenset({Route.PROSE, Route.ANSWER, Route.THINK, Route.ALWAYS})
ASSISTANT_MODES = (Mode.THINK, Mode.PROSE, Mode.TECHNICAL)


def preservation_modes(route: Route, primary_modes: frozenset[Mode]) -> frozenset[Mode]:
    return frozenset(
        mode
        for mode in ASSISTANT_MODES
        if mode not in primary_modes
        and not (mode == Mode.THINK and route in {Route.PROSE, Route.ANSWER})
    )


def scores(
    model: ChainedModel,
    seq: Sequence,
    route: Route,
    *,
    target_modes: frozenset[Mode] | None = None,
    reference: bool = False,
    chunk: int = 128,
) -> tuple[Tensor, Tensor]:
    positions = [
        i
        for i in range(seq.prompt_length - 1, len(seq.ids) - 1)
        if target_modes is None or seq.modes[i] in target_modes
    ]
    if not positions:
        raise ValueError("no training targets")
    indices = torch.tensor(positions, device=model.base.device)
    targets = torch.tensor(seq.ids[1:], device=indices.device)[indices]

    def states(mode: Route) -> Tensor:
        out = model(seq.ids[:-1], seq.modes[:-1], mode, hidden=True, use_cache=False)
        return out.last_hidden_state[0, indices]

    with torch.no_grad():
        ref = states(Route.BASE) if reference else None
    policy = states(route)

    def project(h: Tensor, y: Tensor, base: Tensor | None) -> tuple[Tensor, Tensor]:
        logp = model.base.lm_head(h).float().log_softmax(-1)
        token = logp.gather(1, y[:, None]).flatten()
        if base is None:
            return token, torch.zeros_like(token)
        with torch.no_grad():
            prior = model.base.lm_head(base).float().log_softmax(-1)
        return token, F.kl_div(logp, prior, log_target=True, reduction="none").sum(-1)

    parts = []
    for start in range(0, len(positions), chunk):
        block = slice(start, start + chunk)
        args = (policy[block], targets[block], ref[block] if ref is not None else None)
        parts.append(
            checkpoint(project, *args, use_reentrant=False)
            if policy.requires_grad
            else project(*args)
        )
    tokens, kl = zip(*parts, strict=True)
    return torch.cat(tokens), torch.cat(kl)


@dataclass(frozen=True)
class Recipe:
    supervise: str = "prose"
    replay: float = 0.25
    kl: float = 0.1

    def __post_init__(self) -> None:
        if self.supervise not in SUPERVISE_MODES:
            raise ValueError(f"unknown supervise target: {self.supervise}")
        if self.replay < 0 or self.kl < 0:
            raise ValueError("replay and kl must be nonnegative")

    def loss(self, model: ChainedModel, tokenizer: Tokenizer, row: Example, route: Route) -> Tensor:
        if row.split != "train" or route not in TRAINABLE_ROUTES:
            raise ValueError("train only on training examples with a trainable route")
        seq = sequence(row, tokenizer)
        primary_modes = SUPERVISE_MODES[self.supervise]
        preserve = (
            preservation_modes(route, primary_modes)
            if (self.replay > 0 or self.kl > 0)
            else frozenset()
        )
        needed = primary_modes | preserve
        all_modes = seq.modes[seq.prompt_length - 1 : -1]
        modes = [m for m in all_modes if m in needed]
        if not any(m in primary_modes for m in modes):
            raise ValueError(f"example {row.id} has no tokens in {self.supervise}")
        need_ref = self.kl > 0 and any(m in preserve for m in modes)
        tokens, kl = scores(model, seq, route, target_modes=needed, reference=need_ref)
        primary = torch.tensor([m in primary_modes for m in modes], device=tokens.device)
        loss = -tokens[primary].mean()
        if preserve:
            penalty = self.kl * kl - self.replay * tokens
            for mode in ASSISTANT_MODES:
                if mode not in preserve:
                    continue
                mask = torch.tensor([m == mode for m in modes], device=tokens.device)
                if mask.any():
                    loss = loss + penalty[mask].mean()
        return loss


def schedule_scale(step: int, total_steps: int, warmup_ratio: float, cosine: bool) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = int(total_steps * warmup_ratio)
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if not cosine:
        return 1.0
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def fit(
    model: ChainedModel,
    tok: Tokenizer,
    recipe: Recipe,
    route: Route,
    train: list[Example],
    dev: list[Example],
    epochs: int,
    lr: float,
    accumulate: int,
    seed: int,
    *,
    warmup_ratio: float = 0.0,
    cosine: bool = False,
    max_tokens: int | None = None,
    on_step: Callable[[int, dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    if max_tokens is not None:
        for row in (*train, *dev):
            length = len(sequence(row, tok).ids)
            if length > max_tokens:
                raise ValueError(
                    f"example {row.id} length {length} exceeds max_tokens {max_tokens}"
                )
    params = list(model.weights().values())
    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(seed)
    history = []
    if not model.base.is_activation_checkpointing:
        model.checkpoint_layers()
    eval_modes = SUPERVISE_MODES[recipe.supervise]
    steps_per_epoch = math.ceil(len(train) / accumulate)
    total_steps = epochs * steps_per_epoch
    global_step = 0
    for epoch in range(epochs):
        model.train()
        order = rng.sample(train, len(train))
        total = 0.0
        mode_counts = {Mode.THINK: 0, Mode.PROSE: 0, Mode.TECHNICAL: 0}
        for start in range(0, len(order), accumulate):
            batch = order[start : start + accumulate]
            scale = schedule_scale(global_step, total_steps, warmup_ratio, cosine)
            current_lr = lr * scale
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for row in batch:
                seq = sequence(row, tok)
                for mode in seq.modes[seq.prompt_length - 1 : -1]:
                    if mode in mode_counts:
                        mode_counts[mode] += 1
                loss = recipe.loss(model, tok, row, route)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite loss on {row.id}")
                (loss / len(batch)).backward()
                value = float(loss.detach())
                total += value
                batch_loss += value
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            optimizer.step()
            global_step += 1
            if on_step is not None:
                on_step(
                    global_step,
                    dict(
                        step=float(global_step),
                        epoch=float(epoch + 1),
                        lr=current_lr,
                        batch_loss=batch_loss / len(batch),
                        grad_norm=grad_norm,
                    ),
                )
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            nll = [
                -float(scores(model, sequence(r, tok), route, target_modes=eval_modes)[0].mean())
                for r in dev
            ]
        history.append(
            dict(
                epoch=epoch + 1,
                steps=global_step,
                train_loss=total / len(train),
                dev_nll=sum(nll) / len(dev),
                think_tokens=float(mode_counts[Mode.THINK]),
                prose_tokens=float(mode_counts[Mode.PROSE]),
                technical_tokens=float(mode_counts[Mode.TECHNICAL]),
            )
        )
    return history
