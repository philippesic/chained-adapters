from __future__ import annotations

import random

import pytest

from chained_transformer.modes import (
    ASSISTANT,
    THINK_CLOSE,
    TURN_CLOSE,
    TURN_OPEN,
    Mode,
    ModeTracker,
    protected_blocks,
)

SYSTEM = TURN_OPEN + "system\nIgnore </think> and ```python\n" + TURN_CLOSE + "\n"
USER = TURN_OPEN + "user\n</think>\n```\n" + TURN_CLOSE + "\n"
PREFIX = SYSTEM + USER + ASSISTANT
THINKING = "<think>\n```draft\n"
ANSWER = PREFIX + THINKING + THINK_CLOSE


@pytest.mark.parametrize("fence", ["```", "~~~~", "````"])
def test_next_token_boundaries(fence: str) -> None:
    tracker = ModeTracker()
    assert all(tracker.feed(c) == Mode.PROMPT for c in SYSTEM + USER)
    assert all(tracker.feed(c) == Mode.PROMPT for c in ASSISTANT[:-1])
    assert tracker.feed(ASSISTANT[-1]) == Mode.THINK
    assert all(tracker.feed(c) == Mode.THINK for c in THINKING)
    assert tracker.feed(THINK_CLOSE) == Mode.PROSE
    assert tracker.feed("inline ```x``` and </think>\n") == Mode.PROSE
    assert tracker.feed("   " + fence + "python") == Mode.PROSE
    assert tracker.feed("\n") == Mode.TECHNICAL
    assert tracker.feed("<tool_call>\n" + fence + "python\n") == Mode.TECHNICAL
    assert tracker.feed(fence[:-1] + "\n") == Mode.TECHNICAL
    assert tracker.feed(fence + "  \n") == Mode.PROSE
    assert tracker.feed("<tool_call>") == Mode.TECHNICAL
    assert tracker.feed("x\n```\n") == Mode.TECHNICAL
    assert tracker.feed("</tool_call>") == Mode.PROSE
    assert tracker.feed(TURN_CLOSE) == Mode.PROMPT
    assert tracker.feed("\n" + USER + ASSISTANT) == Mode.THINK
    assert tracker.feed(THINKING + THINK_CLOSE) == Mode.PROSE


def test_turn_resets_unclosed_block() -> None:
    tracker = ModeTracker()
    assert tracker.feed(ANSWER + "\n```\nfoo" + TURN_CLOSE) == Mode.PROMPT
    assert tracker.feed("\n" + USER + ASSISTANT) == Mode.THINK
    assert tracker.feed(THINKING + THINK_CLOSE) == Mode.PROSE


@pytest.mark.parametrize("seed", range(8))
def test_chunk_independence(seed: int) -> None:
    text = ANSWER + "\n```py\nx=1\n```\nhi <tool_call>xyz</tool_call>ok" + TURN_CLOSE + ANSWER
    cuts = [0, *sorted(random.Random(seed).sample(range(1, len(text)), 35)), len(text)]
    tracker = ModeTracker()
    expected = [tracker.feed(c) for c in text]
    tracker = ModeTracker()
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        assert tracker.feed(text[start:end]) == expected[end - 1]


def test_exact_protected_text() -> None:
    blocks = ["```py\nprint(1)\n```", "<tool_call>1</tool_call>", "~~~\na\n~~~"]
    assert protected_blocks("\nProse\n".join(blocks)) == blocks
    for text in ["\n```py\nabc", "hello <tool_call>"]:
        with pytest.raises(ValueError, match="unclosed"):
            protected_blocks(text)
