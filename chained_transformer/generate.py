from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
from torch import Tensor
from transformers import DynamicCache

from chained_transformer.data import Tokenizer, encode
from chained_transformer.model import ROUTE_SLOTS, ChainedModel, Route
from chained_transformer.modes import TURN_CLOSE, TURN_OPEN, Mode, ModeTracker


def sample_next(
    logits: Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    scaled = logits.float() / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        top_logits, top_indices = torch.topk(scaled, k, dim=-1)
        if top_p < 1.0:
            sorted_logits, order = torch.sort(top_logits, descending=True, dim=-1)
            sorted_indices = top_indices.gather(-1, order)
            probs = sorted_logits.softmax(-1)
            cumulative = probs.cumsum(-1) - probs
            sorted_logits = sorted_logits.masked_fill(cumulative > top_p, float("-inf"))
            pick = torch.multinomial(sorted_logits.softmax(-1), num_samples=1, generator=generator)
            return sorted_indices.gather(-1, pick).squeeze(-1)
        pick = torch.multinomial(top_logits.softmax(-1), num_samples=1, generator=generator)
        return top_indices.gather(-1, pick).squeeze(-1)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = sorted_logits.softmax(-1)
        cumulative = probs.cumsum(-1) - probs
        drop = cumulative > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_indices, sorted_logits)
    probs = scaled.softmax(-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


LOOP_PERIODS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def has_repetition_loop(tokens: list[int], min_span: int = 128) -> bool:
    n = len(tokens)
    if n < min_span:
        return False
    for period in LOOP_PERIODS:
        repeats = max(4, (min_span + period - 1) // period)
        span = period * repeats
        if n < span:
            continue
        unit = tokens[n - period :]
        if all(tokens[n - (r + 1) * period : n - r * period] == unit for r in range(1, repeats)):
            return True
    return False


@dataclass
class Session:
    model: ChainedModel
    tokenizer: Tokenizer
    route: Route
    tracker: ModeTracker = field(default_factory=ModeTracker)
    cache: DynamicCache = field(default_factory=DynamicCache)
    processed: int = 0
    active: dict[str, int] = field(default_factory=dict)
    stop: str = "limit"

    @property
    def total_active(self) -> int:
        return sum(self.active.values())

    @torch.no_grad()
    def advance(self, ids: list[int]) -> Tensor:
        modes = [self.tracker.feed(self.tokenizer.decode([i])) for i in ids]
        before = dict(self.model.positions)
        result = self.model(
            ids, modes, self.route, cache=self.cache, use_cache=True, logits_to_keep=1
        )
        for slot, count in self.model.positions.items():
            delta = count - before.get(slot, 0)
            if delta:
                self.active[slot] = self.active.get(slot, 0) + delta
        self.processed += len(ids)
        if result.cache is not self.cache or self.cache.get_seq_length() != self.processed:
            raise RuntimeError("expected a single growing Qwen cache")
        return result.logits[0, -1]

    def stream(
        self,
        prefix: str,
        limit: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        loop_stop: bool = False,
    ) -> Iterator[tuple[str, Mode, str | None]]:
        if limit < 1:
            raise ValueError("token limit must be positive")
        generator = (
            torch.Generator(device=self.model.base.device).manual_seed(seed)
            if temperature > 0
            else None
        )
        slot_map = ROUTE_SLOTS[self.route]
        logits = self.advance(encode(self.tokenizer, prefix))
        self.stop = "limit"
        generated: list[int] = []
        emitted_len = 0
        last_mode = Mode.THINK
        last_slot: str | None = None
        for _ in range(limit):
            mode_before = self.tracker.mode
            slot_before = slot_map.get(mode_before)
            token = int(
                sample_next(
                    logits.unsqueeze(0),
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=generator,
                ).item()
            )
            logits = self.advance([token])
            generated.append(token)
            last_mode = mode_before
            last_slot = slot_before
            piece = self.tokenizer.decode([token])
            if not self.tracker.assistant:
                full = self.tokenizer.decode(generated)
                self.stop = "turn_end" if full.endswith(TURN_CLOSE) else "unexpected_turn"
                clean = full.removesuffix(TURN_CLOSE)
                if len(clean) > emitted_len:
                    yield clean[emitted_len:], mode_before, slot_before
                return
            if piece == "<|endoftext|>":
                full = self.tokenizer.decode(generated)
                if len(full) > emitted_len:
                    yield full[emitted_len:], mode_before, slot_before
                self.stop = "end_of_text"
                return
            full = self.tokenizer.decode(generated)
            safe_end = len(full)
            if full.endswith("\ufffd"):
                safe_end -= 1
            for k in range(min(safe_end, len(TURN_CLOSE) - 1), 0, -1):
                if TURN_CLOSE.startswith(full[safe_end - k : safe_end]):
                    safe_end -= k
                    break
            if safe_end > emitted_len:
                yield full[emitted_len:safe_end], mode_before, slot_before
                emitted_len = safe_end
            if loop_stop and has_repetition_loop(generated):
                if len(full) > emitted_len:
                    yield full[emitted_len:], mode_before, slot_before
                self.stop = "loop"
                return
        final = self.tokenizer.decode(generated)
        if len(final) > emitted_len:
            yield final[emitted_len:], last_mode, last_slot

    def complete(
        self,
        prefix: str,
        limit: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        loop_stop: bool = False,
    ) -> tuple[str, bool]:
        if limit < 1:
            raise ValueError("token limit must be positive")
        generator = (
            torch.Generator(device=self.model.base.device).manual_seed(seed)
            if temperature > 0
            else None
        )
        logits = self.advance(encode(self.tokenizer, prefix))
        self.stop = "limit"
        generated: list[int] = []
        for _ in range(limit):
            token = int(
                sample_next(
                    logits.unsqueeze(0),
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=generator,
                ).item()
            )
            logits = self.advance([token])
            generated.append(token)
            if not self.tracker.assistant:
                text = self.tokenizer.decode(generated)
                self.stop = "turn_end" if text.endswith(TURN_CLOSE) else "unexpected_turn"
                return text.removesuffix(TURN_CLOSE), self.stop == "turn_end"
            if self.tokenizer.decode([token]) == "<|endoftext|>":
                self.stop = "end_of_text"
                break
            if loop_stop and has_repetition_loop(generated):
                self.stop = "loop"
                break
        return self.tokenizer.decode(generated), False


@dataclass
class Completion:
    response: str = ""
    stop: str = "limit"
    processed: int = 0
    active: dict[str, int] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    thinking: int = 0
    mode_tokens: dict[str, int] = field(default_factory=dict)
    handoffs: int = 0


@torch.no_grad()
def complete_batch(
    model: ChainedModel,
    tokenizer: Tokenizer,
    route: Route,
    prefixes: list[str],
    limit: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    loop_stop: bool = False,
) -> list[Completion]:
    if limit < 1 or not prefixes:
        raise ValueError("a positive limit and at least one prompt are required")
    device = model.base.device
    generator = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
    slot_map = ROUTE_SLOTS[route]
    cache = DynamicCache()
    trackers = [ModeTracker() for _ in prefixes]
    outputs = [Completion() for _ in prefixes]
    prev_modes: list[Mode | None] = [None for _ in prefixes]
    generated: list[list[int]] = [[] for _ in prefixes]
    inputs = [encode(tokenizer, p) for p in prefixes]
    width = max(map(len, inputs))
    offsets = torch.tensor([width - len(p) for p in inputs], device=device)[:, None]
    positions = torch.arange(width + limit, device=device)[None, :] - offsets
    attention = positions.ge(0).long()
    positions.clamp_min_(0)
    start = 0
    for step in range(limit):
        tokens = []
        mode_rows = []
        row_slots: list[set[str]] = []
        for idx, (ids, tracker, out) in enumerate(zip(inputs, trackers, outputs, strict=True)):
            pad = (width if step == 0 else 1) - len(ids)
            modes = [tracker.feed(tokenizer.decode([t])) for t in ids]
            out.processed += len(ids)
            used: set[str] = set()
            for mode in modes:
                if step > 0:
                    out.mode_tokens[mode.value] = out.mode_tokens.get(mode.value, 0) + 1
                    prev = prev_modes[idx]
                    if (
                        prev in {Mode.PROSE, Mode.TECHNICAL}
                        and mode
                        in {
                            Mode.PROSE,
                            Mode.TECHNICAL,
                        }
                        and mode != prev
                    ):
                        out.handoffs += 1
                    prev_modes[idx] = mode
                elif ids:
                    prev_modes[idx] = mode
                slot = slot_map.get(mode)
                if slot:
                    out.active[slot] = out.active.get(slot, 0) + 1
                    used.add(slot)
            row_slots.append(used)
            tokens.append([0] * pad + ids)
            mode_rows.append([Mode.PROMPT] * pad + modes)
        end = width + step
        before = dict(model.routing.calls)
        result = model.batch(
            tokens,
            mode_rows,
            route,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            position_ids=positions[:, start:end],
            attention_mask=attention[:, :end],
        )
        if result.cache is not cache or cache.get_seq_length() != end:
            raise RuntimeError("batched cache lost its prefix")
        step_calls = {
            slot: model.routing.calls.get(slot, 0) - before.get(slot, 0)
            for slot in model.adapter_counts
        }
        next_tokens = sample_next(
            result.logits[:, -1],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            generator=generator,
        ).tolist()
        inputs = []
        for i, token in enumerate(next_tokens):
            out = outputs[i]
            if out.stop != "limit":
                inputs.append([])
                continue
            for slot in row_slots[i]:
                out.calls[slot] = out.calls.get(slot, 0) + step_calls[slot]
            generated[i].append(token)
            if not trackers[i].thinking_done:
                out.thinking += 1
            piece = tokenizer.decode([token])
            if piece == "<|endoftext|>":
                out.stop = "end_of_text"
            elif (trackers[i].recent + piece).endswith(TURN_CLOSE):
                out.stop = "turn_end"
            elif (trackers[i].recent + piece).endswith(TURN_OPEN):
                out.stop = "unexpected_turn"
            elif loop_stop and has_repetition_loop(generated[i]):
                out.stop = "loop"
            inputs.append([token] if out.stop == "limit" else [])
        if not any(inputs):
            break
        start = end
    for out, ids in zip(outputs, generated, strict=True):
        out.response = tokenizer.decode(ids).removesuffix(TURN_CLOSE)
    return outputs
