from __future__ import annotations

import random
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
        tokens, kl = scores(model, seq, route, target_modes=None, reference=bool(self.kl))
        modes = seq.modes[seq.prompt_length - 1 : -1]
        primary_modes = SUPERVISE_MODES[self.supervise]
        primary = torch.tensor([m in primary_modes for m in modes], device=tokens.device)
        if not primary.any():
            raise ValueError(f"example {row.id} has no tokens in {self.supervise}")
        loss = -tokens[primary].mean()
        if self.replay > 0 or self.kl > 0:
            penalty = self.kl * kl - self.replay * tokens
            for mode in (Mode.THINK, Mode.PROSE, Mode.TECHNICAL):
                if mode in primary_modes:
                    continue
                if mode == Mode.THINK and route in {Route.PROSE, Route.ANSWER}:
                    continue
                mask = torch.tensor([m == mode for m in modes], device=tokens.device)
                if mask.any():
                    loss = loss + penalty[mask].mean()
        return loss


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
) -> list[dict[str, float]]:
    params = list(model.weights().values())
    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(seed)
    history = []
    if not model.base.is_activation_checkpointing:
        model.checkpoint_layers()
    eval_modes = SUPERVISE_MODES[recipe.supervise]
    for epoch in range(epochs):
        model.train()
        order = rng.sample(train, len(train))
        total = 0.0
        for start in range(0, len(order), accumulate):
            batch = order[start : start + accumulate]
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                loss = recipe.loss(model, tok, row, route)
                if not torch.isfinite(loss):
                    raise ValueError(f"nonfinite loss on {row.id}")
                (loss / len(batch)).backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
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
                train_loss=total / len(train),
                dev_nll=sum(nll) / len(dev),
            )
        )
    return history
