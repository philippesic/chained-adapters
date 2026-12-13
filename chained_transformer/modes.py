from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

TURN_OPEN = "<|im_start|>"
TURN_CLOSE = "<|im_end|>"
ASSISTANT = TURN_OPEN + "assistant\n"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"


class Mode(StrEnum):
    PROMPT = "prompt"
    THINK = "think"
    PROSE = "prose"
    TECHNICAL = "technical"


@dataclass
class ModeTracker:
    assistant: bool = False
    thinking_done: bool = False
    fence: str = ""
    tool: bool = False
    line: str = ""
    recent: str = ""

    @property
    def mode(self) -> Mode:
        if not self.assistant:
            return Mode.PROMPT
        if not self.thinking_done:
            return Mode.THINK
        if self.fence or self.tool:
            return Mode.TECHNICAL
        return Mode.PROSE

    def feed(self, piece: str) -> Mode:
        for char in piece:
            self.recent = (self.recent + char)[-len(ASSISTANT) :]
            if self.recent.endswith((TURN_OPEN, TURN_CLOSE)):
                self.assistant = self.thinking_done = self.tool = False
                self.line = self.fence = ""
            elif self.recent.endswith(ASSISTANT):
                self.assistant = True
            elif self.assistant:
                self._read(char)
        return self.mode

    def _read(self, char: str) -> None:
        if not self.thinking_done:
            self.thinking_done = self.recent.endswith(THINK_CLOSE)
        elif self.tool:
            self.tool = not self.recent.endswith(TOOL_CLOSE)
        elif not self.fence and self.recent.endswith(TOOL_OPEN):
            self.tool = True
            self.line = ""
        elif char != "\n":
            self.line += char
        else:
            line = self.line.strip()
            self.line = ""
            if self.fence:
                if line.startswith(self.fence) and not line.strip(self.fence[0]):
                    self.fence = ""
            elif line.startswith(("```", "~~~")):
                info = line.lstrip(line[0])
                if line[0] == "~" or "`" not in info:
                    self.fence = line[: len(line) - len(info)]


def protected_blocks(answer: str) -> list[str]:
    tracker = ModeTracker()
    tracker.feed(ASSISTANT + THINK_CLOSE)
    blocks = []
    start = 0
    for i, char in enumerate(answer):
        was_prose = tracker.mode == Mode.PROSE
        if (tracker.feed(char) == Mode.PROSE) == was_prose:
            continue
        if was_prose:
            start = i + 1 - len(TOOL_OPEN) if tracker.tool else answer.rfind("\n", 0, i) + 1
        else:
            blocks.append(answer[start : i + 1].rstrip("\n"))
    ended_in_block = tracker.mode != Mode.PROSE
    if tracker.feed("\n") != Mode.PROSE:
        raise ValueError("unclosed code fence or tool call")
    if ended_in_block:
        blocks.append(answer[start:])
    return blocks
