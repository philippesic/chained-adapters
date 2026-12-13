from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch
from torch import Tensor, nn
from transformers import Qwen3ForCausalLM

from chained_transformer.modes import Mode


class Route(StrEnum):
    BASE = "base"
    PROSE = "prose"
    ANSWER = "answer"
    THINK = "think"
    ALWAYS = "always"
    COMPOSE = "compose"


ROUTE_SLOTS: dict[Route, dict[Mode, str]] = {
    Route.BASE: {},
    Route.PROSE: {Mode.PROSE: "adapter"},
    Route.ANSWER: {Mode.PROSE: "adapter", Mode.TECHNICAL: "adapter"},
    Route.THINK: {Mode.THINK: "adapter"},
    Route.ALWAYS: {m: "adapter" for m in Mode},
    Route.COMPOSE: {Mode.THINK: "think", Mode.PROSE: "writer"},
}

TARGETS: dict[str, tuple[str, ...]] = {
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "qo+mlp": ("gate_proj", "up_proj", "down_proj", "q_proj", "o_proj"),
    "all": ("gate_proj", "up_proj", "down_proj", "q_proj", "o_proj", "k_proj", "v_proj"),
}


@dataclass
class Routing:
    active: dict[str, Tensor] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    @contextmanager
    def use(self, active: dict[str, Tensor]) -> Iterator[None]:
        previous, self.active = self.active, active
        try:
            yield
        finally:
            self.active = previous

    def contexts(self) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
        return nullcontext(), self.use(self.active)


class LoRA(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, device: torch.device):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False, device=device)
        self.up = nn.Linear(rank, out_features, bias=False, device=device)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.up(self.down(x))


class SwitchedLinear(nn.Module):
    def __init__(self, linear: nn.Linear, routing: Routing):
        super().__init__()
        self.linear = linear
        self.adapters = nn.ModuleDict()
        self.routing = routing

    def add(self, name: str, rank: int) -> LoRA:
        if name in self.adapters:
            raise ValueError(f"duplicate adapter slot: {name}")
        adapter = LoRA(
            self.linear.in_features, self.linear.out_features, rank, self.linear.weight.device
        )
        self.adapters[name] = adapter
        return adapter

    def forward(self, x: Tensor) -> Tensor:
        y = self.linear(x)
        if not self.routing.active:
            return y
        x_float = x.float()
        for name, mask in self.routing.active.items():
            if name not in self.adapters:
                continue
            self.routing.calls[name] = self.routing.calls.get(name, 0) + 1
            delta = self.adapters[name](x_float).to(y.dtype)
            y = torch.where(mask, y + delta, y)
        return y


class ChainedModel(nn.Module):
    def __init__(self, base: Qwen3ForCausalLM):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.routing = Routing()
        self.wrapped: dict[tuple[int, str], SwitchedLinear] = {}
        self.adapter_counts: dict[str, int] = {}
        self.positions: dict[str, int] = {}

    def add_adapter(
        self,
        name: str,
        rank: int = 8,
        targets: str = "qo+mlp",
        last_layers: int | None = None,
    ) -> None:
        if rank < 1:
            raise ValueError("rank must be positive")
        if targets not in TARGETS:
            raise ValueError(f"unknown targets: {targets}")
        if name in self.adapter_counts:
            raise ValueError(f"adapter already registered: {name}")
        layers = self.base.model.layers
        if last_layers is not None and not 1 <= last_layers <= len(layers):
            raise ValueError(f"last_layers must be between 1 and {len(layers)}")
        start = 0 if last_layers is None else len(layers) - last_layers
        count = 0
        for idx in range(start, len(layers)):
            layer = layers[idx]
            for proj in TARGETS[targets]:
                key = (idx, proj)
                switched = self.wrapped.get(key)
                if switched is None:
                    parent = layer.mlp if proj in TARGETS["mlp"] else layer.self_attn
                    linear = getattr(parent, proj)
                    if not isinstance(linear, nn.Linear):
                        raise TypeError(f"expected a Qwen3 linear layer at {proj}")
                    switched = SwitchedLinear(linear, self.routing)
                    setattr(parent, proj, switched)
                    self.wrapped[key] = switched
                switched.add(name, rank)
                count += 1
        self.adapter_counts[name] = count
        self.positions[name] = 0

    def weights(self, name: str = "adapter") -> dict[str, nn.Parameter]:
        if name not in self.adapter_counts:
            raise ValueError(f"unknown adapter slot: {name}")
        result: dict[str, nn.Parameter] = {}
        for (idx, proj), switched in self.wrapped.items():
            if name not in switched.adapters:
                continue
            for param_name, param in switched.adapters[name].named_parameters():
                result[f"layers.{idx}.{proj}.{param_name}"] = param
        return result

    def checkpoint_layers(self) -> None:
        self.base.activation_checkpointing_enable(
            activation_checkpointing_kwargs={
                "use_reentrant": False,
                "context_fn": self.routing.contexts,
            }
        )

    def forward(self, ids: list[int], modes: list[Mode], route: Route, **kwargs: Any) -> Any:
        return self.batch([ids], [modes], route, **kwargs)

    def batch(
        self,
        ids: list[list[int]],
        modes: list[list[Mode]],
        route: Route,
        *,
        hidden: bool = False,
        **kwargs: Any,
    ) -> Any:
        if (
            not ids
            or not ids[0]
            or any(
                len(row) != len(ids[0]) or len(row) != len(row_modes)
                for row, row_modes in zip(ids, modes, strict=True)
            )
        ):
            raise ValueError("supply one routing mode per input token in a rectangular batch")
        device = self.base.device
        slot_map = ROUTE_SLOTS[route]
        active: dict[str, Tensor] = {}
        counts: dict[str, int] = {}
        for slot in dict.fromkeys(slot_map.values()):
            if slot not in self.adapter_counts:
                raise ValueError(f"route {route} requires adapter slot {slot!r}")
            flags = [[slot_map.get(m) == slot for m in row] for row in modes]
            count = sum(sum(row) for row in flags)
            counts[slot] = count
            if count:
                total = len(ids) * len(ids[0])
                active[slot] = (
                    torch.ones((), device=device, dtype=torch.bool)
                    if count == total
                    else torch.tensor(flags, device=device, dtype=torch.bool).unsqueeze(-1)
                )
        before = dict(self.routing.calls)
        with self.routing.use(active):
            fn = self.base.model if hidden else self.base
            result = fn(input_ids=torch.tensor(ids, device=device), **kwargs)
        for slot in self.adapter_counts:
            delta = self.routing.calls.get(slot, 0) - before.get(slot, 0)
            expected = self.adapter_counts[slot] if slot in active else 0
            if delta != expected:
                raise RuntimeError(f"adapter {slot!r} calls disagree with {route} routing")
            self.positions[slot] += counts.get(slot, 0)
        return result
