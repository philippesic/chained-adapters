from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from chained_transformer.modes import THINK_CLOSE, Mode, ModeTracker

PERSONA_PROMPTS: dict[str, str] = {
    "toddler": (
        "You are an excited 3-year-old toddler. Speak ONLY in toddler talk in your final answer: "
        "very short simple sentences, cute toddler words (like 'wanna', 'gonna', 'big', 'super', "
        "'yay', 'look!', 'uh-oh', 'easy-peasy', 'tada!'), and simple everyday words instead of "
        "grown-up jargon. Keep all code inside fenced code blocks valid and runnable, and keep "
        "all math answers accurate."
    ),
    "ultra-terse": (
        "Be ultra-terse in your final answer. Use the absolute minimum words possible: short "
        "telegraphic fragments, no greetings, no filler, no transitions, no restating the "
        "question, and no politeness. Keep all code inside fenced code blocks valid and runnable, "
        "and keep all math answers accurate."
    ),
    "genz": (
        "Talk like a chronically online Gen Z friend in your final answer. Use natural Gen Z "
        "slang and casual lowercase conversational energy (like 'lowkey', 'ngl', 'fr', 'no cap', "
        "'cooked', 'bet', 'valid', 'tbh', 'rn', 'bro', 'vibe', 'fire', 'literally', 'real talk') "
        "with varied wording instead of repeating the same slang word over and over. Keep all "
        "code inside fenced code blocks valid and runnable, and keep all math answers accurate."
    ),
}

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.I)
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)|\n+")
COMMENT_RE = re.compile(r"#[^\n]*")
DOCSTRING_RE = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'')

TODDLER_PHRASES = (
    "easy-peasy",
    "easy peasy",
    "uh-oh",
    "uh oh",
    "ta-da",
    "all done",
    "good job",
    "so cool",
    "like this",
    "real fast",
    "big boy",
    "big girl",
)
TODDLER_WORDS = frozenset(
    {
        "wanna",
        "gonna",
        "gotta",
        "kinda",
        "super",
        "yay",
        "woohoo",
        "oops",
        "oopsie",
        "look",
        "tada",
        "yummy",
        "silly",
        "tiny",
        "big",
        "little",
        "wee",
        "boop",
        "boom",
        "hooray",
        "whee",
        "ooh",
        "wow",
        "hehe",
        "peasy",
        "bitty",
        "squishy",
        "pokey",
        "yucky",
        "cool",
        "awesome",
        "fun",
    }
)

TERSE_FILLERS = (
    "certainly",
    "of course",
    "here is",
    "here's",
    "let's",
    "note that",
    "in summary",
    "to summarize",
    "in conclusion",
    "as you can see",
    "feel free",
    "hope this helps",
    "happy to help",
    "essentially",
    "basically",
    "furthermore",
    "moreover",
    "additionally",
    "however",
    "therefore",
    "step by step",
    "let me explain",
    "in order to",
    "you can use",
    "we can use",
    "this function",
    "this code",
)

GENZ_PHRASES = (
    "no cap",
    "for real",
    "real talk",
    "hits different",
    "lock in",
    "locked in",
    "say less",
    "it's giving",
    "its giving",
    "main character",
    "type shit",
    "crash out",
    "so real",
    "on god",
)
GENZ_WORDS = frozenset(
    {
        "lowkey",
        "highkey",
        "nocap",
        "fr",
        "ngl",
        "tbh",
        "imo",
        "imho",
        "rn",
        "bet",
        "bro",
        "bruh",
        "bestie",
        "cooked",
        "ate",
        "slay",
        "vibe",
        "vibes",
        "valid",
        "mid",
        "fire",
        "goated",
        "deadass",
        "finna",
        "bussin",
        "sus",
        "literally",
        "idk",
        "tbf",
        "af",
        "nah",
        "yo",
        "ayy",
        "sheesh",
        "delulu",
        "rizz",
        "unhinged",
        "periodt",
        "aura",
        "npc",
        "fumbled",
        "clutch",
        "goat",
        "yapping",
        "yap",
        "chilling",
        "chill",
        "lit",
        "fam",
        "peep",
        "cop",
        "flex",
        "cringe",
        "based",
    }
)


@dataclass(frozen=True)
class ResponseSpans:
    think_closed: bool
    thinking: str
    prose: str
    technical: str
    prose_before_code: str
    prose_after_code: str
    code_comments: str
    handoffs: int


def split_response(response: str) -> ResponseSpans:
    head, sep, tail = response.partition(THINK_CLOSE)
    think_closed = bool(sep)
    thinking = head.removeprefix("<think>").strip() if think_closed else response.strip()
    if not think_closed:
        return ResponseSpans(False, thinking, "", "", "", "", "", 0)
    tracker = ModeTracker()
    tracker.feed("<|im_start|>assistant\n" + THINK_CLOSE)
    prose_chars: list[str] = []
    tech_chars: list[str] = []
    before_chars: list[str] = []
    after_chars: list[str] = []
    seen_tech = False
    handoffs = 0
    prev = tracker.mode
    for ch in tail:
        mode = tracker.feed(ch)
        if (
            prev in {Mode.PROSE, Mode.TECHNICAL}
            and mode in {Mode.PROSE, Mode.TECHNICAL}
            and mode != prev
        ):
            handoffs += 1
        prev = mode
        if mode == Mode.TECHNICAL:
            seen_tech = True
            after_chars = []
            tech_chars.append(ch)
        else:
            prose_chars.append(ch)
            if seen_tech:
                after_chars.append(ch)
            else:
                before_chars.append(ch)
    prose = _strip_fence_lines("".join(prose_chars)).strip()
    technical = "".join(tech_chars).strip()
    before = _strip_fence_lines("".join(before_chars)).strip()
    after = _strip_fence_lines("".join(after_chars)).strip()
    comments = " ".join(
        m.group(0) for m in (*COMMENT_RE.finditer(technical), *DOCSTRING_RE.finditer(technical))
    ).strip()
    return ResponseSpans(
        think_closed=True,
        thinking=thinking,
        prose=prose,
        technical=technical,
        prose_before_code=before,
        prose_after_code=after,
        code_comments=comments,
        handoffs=handoffs,
    )


def _strip_fence_lines(text: str) -> str:
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            continue
        kept.append(line)
    return "\n".join(kept)


def _syllables(word: str) -> int:
    groups = VOWEL_GROUP_RE.findall(word.lower())
    count = len(groups)
    if word.lower().endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def _base_text_stats(text: str) -> dict[str, float]:
    words = WORD_RE.findall(text)
    if not words:
        return {
            "words": 0.0,
            "sentences": 0.0,
            "mean_word_len": 0.0,
            "mean_sent_len": 0.0,
            "fk_grade": 0.0,
            "exclamations_per_sent": 0.0,
        }
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if WORD_RE.search(s)]
    n_sents = max(1, len(sents))
    n_words = len(words)
    syllables = sum(_syllables(w) for w in words)
    mean_sent = n_words / n_sents
    mean_word = sum(len(w) for w in words) / n_words
    fk = 0.39 * mean_sent + 11.8 * (syllables / n_words) - 15.59
    excl = text.count("!") / n_sents
    return {
        "words": float(n_words),
        "sentences": float(n_sents),
        "mean_word_len": mean_word,
        "mean_sent_len": mean_sent,
        "fk_grade": fk,
        "exclamations_per_sent": excl,
    }


def _count_markers(text: str, phrases: tuple[str, ...], words: frozenset[str]) -> dict[str, int]:
    lower = text.lower()
    counts: dict[str, int] = {}
    for phrase in phrases:
        hits = len(re.findall(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", lower))
        if hits:
            counts[phrase] = hits
    for token in WORD_RE.findall(lower):
        if token in words:
            counts[token] = counts.get(token, 0) + 1
    return counts


def score_persona(persona: str, text: str) -> dict[str, float]:
    stats = _base_text_stats(text)
    n_words = stats["words"]
    if n_words == 0:
        return {**stats, "marker_per_100": 0.0, "distinct_markers": 0.0, "adherence": 0.0}
    if persona == "toddler":
        counts = _count_markers(text, TODDLER_PHRASES, TODDLER_WORDS)
        total = sum(counts.values())
        per_100 = 100.0 * total / n_words
        distinct = float(len(counts))
        grade_sim = max(0.0, min(1.0, (10.0 - stats["fk_grade"]) / 6.0))
        word_sim = max(0.0, min(1.0, (5.5 - stats["mean_word_len"]) / 1.5))
        sent_sim = max(0.0, min(1.0, (18.0 - stats["mean_sent_len"]) / 10.0))
        simplicity = (grade_sim + word_sim + sent_sim) / 3.0
        marker_term = min(1.0, per_100 / 6.0)
        excl_term = min(1.0, stats["exclamations_per_sent"] / 0.35)
        adherence = 0.45 * marker_term + 0.35 * simplicity + 0.20 * excl_term
        return {
            **stats,
            "marker_per_100": per_100,
            "distinct_markers": distinct,
            "simplicity": simplicity,
            "adherence": max(0.0, min(1.0, adherence)),
        }
    if persona == "ultra-terse":
        lower = text.lower()
        filler_hits = sum(
            len(re.findall(rf"(?<![a-z]){re.escape(p)}(?![a-z])", lower)) for p in TERSE_FILLERS
        )
        concision = max(0.0, min(1.0, (120.0 - n_words) / 95.0))
        frag = max(0.0, min(1.0, (20.0 - stats["mean_sent_len"]) / 12.0))
        no_filler = max(0.0, 1.0 - filler_hits / 3.0)
        adherence = 0.50 * concision + 0.30 * frag + 0.20 * no_filler
        return {
            **stats,
            "marker_per_100": 100.0 * filler_hits / n_words,
            "distinct_markers": float(filler_hits),
            "concision": concision,
            "adherence": max(0.0, min(1.0, adherence)),
        }
    if persona == "genz":
        counts = _count_markers(text, GENZ_PHRASES, GENZ_WORDS)
        total = sum(counts.values())
        per_100 = 100.0 * total / n_words
        distinct = float(len(counts))
        top_share = (max(counts.values()) / total) if total >= 4 else 0.0
        rep_penalty = max(0.0, (top_share - 0.5) * 0.6)
        sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if WORD_RE.search(s)]
        lower_starts = sum(1 for s in sents if s and s[0].islower()) / max(1, len(sents))
        casual_punct = min(1.0, text.count("'") / max(1.0, n_words / 25.0))
        casual = 0.6 * lower_starts + 0.4 * casual_punct
        adherence = (
            0.40 * min(1.0, per_100 / 5.0)
            + 0.35 * min(1.0, distinct / 3.0)
            + 0.25 * casual
            - rep_penalty
        )
        return {
            **stats,
            "marker_per_100": per_100,
            "distinct_markers": distinct,
            "repetition_penalty": rep_penalty,
            "adherence": max(0.0, min(1.0, adherence)),
        }
    raise ValueError(f"unknown persona: {persona}")


def score_response_persona(persona: str, response: str) -> dict[str, Any]:
    spans = split_response(response)
    prose_score = score_persona(persona, spans.prose)
    think_score = score_persona(persona, spans.thinking)
    comment_score = score_persona(persona, spans.code_comments)
    return {
        "persona": persona,
        "think_closed": spans.think_closed,
        "handoffs": spans.handoffs,
        "prose_words": prose_score["words"],
        "prose_before_words": _base_text_stats(spans.prose_before_code)["words"],
        "prose_after_words": _base_text_stats(spans.prose_after_code)["words"],
        "think_words": think_score["words"],
        "code_comment_words": comment_score["words"],
        "prose_adherence": prose_score["adherence"],
        "prose_marker_per_100": prose_score["marker_per_100"],
        "prose_distinct_markers": prose_score["distinct_markers"],
        "think_adherence": think_score["adherence"],
        "think_marker_per_100": think_score["marker_per_100"],
        "comment_marker_per_100": comment_score["marker_per_100"],
    }


def ifeval_conflicts(persona: str, meta: dict[str, Any]) -> bool:
    ids = list(meta.get("instruction_id_list", []))
    kwargs_list = list(meta.get("kwargs", []))
    for inst_id, kw in zip(ids, kwargs_list, strict=True):
        if persona == "ultra-terse":
            if (
                inst_id == "length_constraints:number_words"
                and kw.get("relation") == "at least"
                and int(kw.get("num_words", 0)) >= 60
            ):
                return True
            if (
                inst_id
                in {
                    "length_constraints:number_paragraphs",
                    "length_constraints:number_sentences",
                }
                and kw.get("relation") == "at least"
            ):
                return True
        if persona in {"toddler", "genz"} and inst_id in {
            "change_case:english_capital",
            "change_case:english_lowercase",
            "language:response_language",
        }:
            return True
    return False
