"""Tests for bounded, offset-preserving transcript scanning."""

import re

from src.rules.chunks import (
    MAX_SCAN_CHUNK_CHARS,
    SCAN_CHUNK_OVERLAP_CHARS,
    iter_pattern_matches,
)


def test_pattern_crossing_chunk_boundary_keeps_absolute_span_and_is_unique() -> None:
    """Overlapping windows find a boundary-spanning phrase once at its true offset."""
    core_chars = MAX_SCAN_CHUNK_CHARS - 2 * SCAN_CHUNK_OVERLAP_CHARS
    prefix = "x" * (core_chars - 4) + " "
    phrase = "identity verified"
    text = prefix + phrase + " " + ("y" * MAX_SCAN_CHUNK_CHARS)
    matches = list(iter_pattern_matches(re.compile(r"\bidentity verified\b"), text))

    assert len(matches) == 1
    chunk, match = matches[0]
    assert chunk.offset + match.start() == len(prefix)
