from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from chained_transformer.modes import (
    ASSISTANT,
    THINK_CLOSE,
    TURN_CLOSE,
    TURN_OPEN,
    Mode,
    ModeTracker,
    protected_blocks,
)

FORBIDDEN_MARKERS = (TURN_OPEN, TURN_CLOSE, "<think>", THINK_CLOSE, "<|endoftext|>")


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


def user_turn(prompt: str, system: str | None = None) -> str:
    head = f"{TURN_OPEN}system\n{system}{TURN_CLOSE}\n" if system else ""
    return f"{head}{TURN_OPEN}user\n{prompt}{TURN_CLOSE}\n{ASSISTANT}"


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    source: str
    prompt: str
    thinking: str
    answer: str
    system: str | None = None

    def __post_init__(self) -> None:
        if self.split not in {"train", "dev", "audit"}:
            raise ValueError("split must be train, dev or audit")
        fields = [self.id, self.source, self.prompt, self.thinking, self.answer]
        if self.system is not None:
            fields.append(self.system)
        for text in fields:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty field, including thinking, is invalid")
            if any(tag in text for tag in FORBIDDEN_MARKERS):
                raise ValueError("unexpected chat marker")
        protected_blocks(self.answer)

    @property
    def prefix(self) -> str:
        return user_turn(self.prompt, self.system)

    @property
    def handoff(self) -> str:
        return self.prefix + "<think>\n" + self.thinking + "\n" + THINK_CLOSE


def read_examples(path: Path) -> list[Example]:
    rows = []
    splits: dict[str, str] = {}
    seen: set[str] = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = Example(**json.loads(line))
            if row.id in seen:
                raise ValueError("duplicate example id")
            seen.add(row.id)
            prompt_key = " ".join(row.prompt.casefold().split())
            if splits.setdefault(prompt_key, row.split) != row.split:
                raise ValueError("prompt crosses splits")
            rows.append(row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    return rows


@dataclass(frozen=True)
class Sequence:
    ids: list[int]
    modes: list[Mode]
    prompt_length: int


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def sequence(row: Example, tokenizer: Tokenizer) -> Sequence:
    prompt_len = len(encode(tokenizer, row.prefix))
    prefix = encode(tokenizer, row.handoff)
    ids = prefix + encode(tokenizer, "\n\n" + row.answer + TURN_CLOSE)
    tracker = ModeTracker()
    modes = [tracker.feed(tokenizer.decode([i])) for i in ids]
    if (
        any(m != Mode.PROMPT for m in modes[: prompt_len - 1])
        or any(m != Mode.THINK for m in modes[prompt_len - 1 : len(prefix) - 1])
        or modes[len(prefix) - 1] != Mode.PROSE
        or tracker.assistant
    ):
        raise ValueError("tokenizer did not preserve Qwen chat markers")
    return Sequence(ids, modes, prompt_len)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate examples without loading a model")
    parser.add_argument("path", type=Path)
    options = parser.parse_args()
    examples = read_examples(options.path)
    print(f"{len(examples)} examples", dict(Counter(r.split for r in examples)))
