"""Bounded text scanning for large transcript turns.

Invariant: Every match start is scanned in exactly one core region, with enough
overlap to preserve matches and their local context across chunk boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

MAX_SCAN_CHUNK_CHARS = 64 * 1024
SCAN_CHUNK_OVERLAP_CHARS = 2048
_SCAN_CORE_CHARS = MAX_SCAN_CHUNK_CHARS - 2 * SCAN_CHUNK_OVERLAP_CHARS


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A bounded text window and the non-overlapping region it owns."""

    offset: int
    text: str
    core_start: int
    core_end: int


def iter_text_chunks(text: str) -> Iterator[TextChunk]:
    """Yield bounded windows whose cores partition the original text."""
    for core_start in range(0, max(len(text), 1), _SCAN_CORE_CHARS):
        core_end = min(core_start + _SCAN_CORE_CHARS, len(text))
        window_start = max(0, core_start - SCAN_CHUNK_OVERLAP_CHARS)
        window_end = min(len(text), core_end + SCAN_CHUNK_OVERLAP_CHARS)
        yield TextChunk(
            offset=window_start,
            text=text[window_start:window_end],
            core_start=core_start - window_start,
            core_end=core_end - window_start,
        )


def iter_pattern_matches(
    pattern: re.Pattern[str], text: str
) -> Iterator[tuple[TextChunk, re.Match[str]]]:
    """Yield matches once, assigning each to the chunk containing its start."""
    if len(text) <= MAX_SCAN_CHUNK_CHARS:
        chunk = TextChunk(0, text, 0, len(text))
        for match in pattern.finditer(text):
            yield chunk, match
        return
    for chunk in iter_text_chunks(text):
        for match in pattern.finditer(chunk.text):
            if chunk.core_start <= match.start() < chunk.core_end:
                yield chunk, match


def first_pattern_match(
    pattern: re.Pattern[str], text: str
) -> tuple[TextChunk, re.Match[str]] | None:
    """Return the earliest match in text while scanning bounded windows."""
    if len(text) <= MAX_SCAN_CHUNK_CHARS:
        match = pattern.search(text)
        if match is None:
            return None
        return TextChunk(0, text, 0, len(text)), match
    return next(iter_pattern_matches(pattern, text), None)


def adjacent_turn_window(
    left: str, right: str, max_chars: int = SCAN_CHUNK_OVERLAP_CHARS
) -> tuple[str, int, int]:
    """Return a bounded join window and its left-text offset and boundary."""
    left_fragment = left[-max_chars:]
    right_fragment = right[:max_chars]
    return (
        f"{left_fragment} {right_fragment}",
        len(left) - len(left_fragment),
        len(left_fragment) + 1,
    )
