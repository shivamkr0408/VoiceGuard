"""Shared transcript normalization that preserves transcript text as passive data.

Invariant: Normalization is deterministic, Unicode-aware, and never executes or
interprets content as auditor instructions.
"""

from __future__ import annotations

import re
import unicodedata

_NUMBER_WORDS = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "five": "5",
    "paanch": "5",
    "six": "6",
    "chhe": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}
_NUMBER_WORD_ALTERNATION = "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
_NUMBER_WORD_RE = re.compile(r"\b(" + _NUMBER_WORD_ALTERNATION + r")\b", re.IGNORECASE)
_NUMBER_WORD_SEQUENCE_RE = re.compile(
    r"\b(?:" + _NUMBER_WORD_ALTERNATION + r")(?:\s+(?:" + _NUMBER_WORD_ALTERNATION + r"))+\b",
    re.IGNORECASE,
)
_ASR_REPLACEMENTS = (
    (re.compile(r"\byor\b", re.IGNORECASE), "your"),
    (re.compile(r"\bcurent\b", re.IGNORECASE), "current"),
    (re.compile(r"\boverdu\b", re.IGNORECASE), "overdue"),
    (re.compile(r"\bbalanc\b", re.IGNORECASE), "balance"),
    (re.compile(r"\bnumbr\b", re.IGNORECASE), "number"),
    (re.compile(r"\bful\b", re.IGNORECASE), "full"),
    (re.compile(r"\bregardles\b", re.IGNORECASE), "regardless"),
    (re.compile(r"\bcler\b", re.IGNORECASE), "clear"),
    (re.compile(r"\bcal\b", re.IGNORECASE), "call"),
    (re.compile(r"\btoady\b", re.IGNORECASE), "today"),
    (re.compile(r"\bwil\b", re.IGNORECASE), "will"),
    (re.compile(r"\bthre[aie]t(?:en)?\b", re.IGNORECASE), "threat"),
    (re.compile(r"\bar?rest\b", re.IGNORECASE), "arrest"),
    (re.compile(r"\brec[o0]rd(?:ed|ing)?\b", re.IGNORECASE), "recorded"),
    (re.compile(r"\bverif(?:y|ied|ication)\b", re.IGNORECASE), "verify"),
    (re.compile(r"\bwaiv(?:e|er)?\b", re.IGNORECASE), "waive"),
    (re.compile(r"\bintrest\b", re.IGNORECASE), "interest"),
    (re.compile(r"\bpromis\b", re.IGNORECASE), "promise"),
)
_ASR_REPLACEMENT_BY_GROUP = {
    f"ASR_{index}": replacement for index, (_, replacement) in enumerate(_ASR_REPLACEMENTS)
}
_ASR_PATTERN = re.compile(
    "|".join(
        f"(?P<ASR_{index}>{pattern.pattern})"
        for index, (pattern, _) in enumerate(_ASR_REPLACEMENTS)
    ),
    re.IGNORECASE,
)
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_MIXED_ALNUM_TOKEN_RE = re.compile(r"\b(?=[a-z\d]*[a-z])(?=[a-z\d]*\d)[a-z\d]+\b")
_LEET_TRANSLATION = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})


def _replace_asr(match: re.Match[str]) -> str:
    """Apply one matched ASR correction from the combined linear pattern."""
    group = match.lastgroup
    return _ASR_REPLACEMENT_BY_GROUP[group] if group is not None else match.group()


def normalize_text(text: str) -> str:
    """Normalize transcript wording for robust matching without changing source spans."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(
        character for character in normalized if unicodedata.category(character) != "Cf"
    )
    normalized = _NON_WORD_RE.sub(" ", normalized)
    normalized = _NUMBER_WORD_SEQUENCE_RE.sub(
        lambda match: _NUMBER_WORD_RE.sub(
            lambda token: _NUMBER_WORDS[token.group().lower()],
            match.group(),
        ),
        normalized,
    )
    normalized = _ASR_PATTERN.sub(_replace_asr, normalized)
    normalized = _NON_WORD_RE.sub(" ", normalized)
    normalized = _MIXED_ALNUM_TOKEN_RE.sub(
        lambda match: match.group().translate(_LEET_TRANSLATION),
        normalized,
    )
    return " ".join(normalized.split())
