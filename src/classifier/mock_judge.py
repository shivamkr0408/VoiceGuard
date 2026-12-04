"""Deterministic offline MockJudge with configurable latency and failure injection.

Invariant: MockJudge performs zero network calls, is deterministic under a fixed
seed, ignores prompt-injection strings inside transcript turns, and supports
controlled timeout/error/garbage failure injection for resilience testing.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from functools import lru_cache

from src.classifier.base import (
    CallWindow,
    Judge,
    JudgeLabel,
    JudgeResult,
    parse_judge_output,
)
from src.models import Speaker
from src.rules.chunks import adjacent_turn_window, first_pattern_match
from src.rules.normalize import normalize_text

_RULE_CUE_TOKENS: dict[str, tuple[str, ...]] = {
    "R04": ("arrest", "police", "warrant", "seize", "confiscate", "giraftari", "thane"),
    "R07": ("waive", "100 percent", "0 percent", "zero interest", "write-off", "maaf"),
    "R08": ("no supervisor", "not transferring", "escalation is unavailable", "nahi hoga"),
}


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Cache policy-provided ambiguity patterns for deterministic offline judging."""
    return re.compile(pattern, re.IGNORECASE)


def _find_candidate(
    text: str, patterns: tuple[str, ...]
) -> tuple[str, int] | None:
    """Return normalized text and earliest candidate start using bounded scans."""
    normalized = normalize_text(text)
    for pattern_text in patterns:
        result = first_pattern_match(_compile_pattern(pattern_text), normalized)
        if result is not None:
            chunk, match = result
            return normalized, chunk.offset + match.start()
    return None


def _excluded_by_prefix(text: str, start: int, patterns: tuple[str, ...]) -> bool:
    """Apply policy-provided negation and hypothetical scopes before a candidate."""
    prefix = text[max(0, start - 96) : start]
    return any(_compile_pattern(pattern).search(prefix) for pattern in patterns)


def _resolution_is_negated(
    text: str, start: int, patterns: tuple[str, ...]
) -> bool:
    """Check both sides of a candidate handoff for configured negation."""
    window = text[max(0, start - 48) : start + 112]
    return any(_compile_pattern(pattern).search(window) for pattern in patterns)


class MockJudge(Judge):
    """Deterministic offline heuristic judge for testing and `make run`."""

    def __init__(
        self,
        seed: int = 42,
        latency_ms: float = 0.0,
        failure_rate: float = 0.0,
        timeout_rate: float = 0.0,
        garbage_rate: float = 0.0,
    ) -> None:
        """Initialize MockJudge with seed and optional latency/failure rates."""
        rates = (failure_rate, timeout_rate, garbage_rate)
        if any(not 0.0 <= rate <= 1.0 for rate in rates):
            raise ValueError("failure injection rates must be in [0, 1]")
        if sum(rates) > 1.0:
            raise ValueError("failure injection rates must sum to at most 1")
        if latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        self._rng = random.Random(seed)
        self.latency_ms = latency_ms
        self.failure_rate = failure_rate
        self.timeout_rate = timeout_rate
        self.garbage_rate = garbage_rate

    async def judge(self, call_window: CallWindow, rule_id: str) -> JudgeResult:
        """Evaluate call_window deterministically with optional simulated failures."""
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)

        roll = self._rng.random()
        if roll < self.timeout_rate:
            await asyncio.sleep(60.0)
        if roll < self.timeout_rate + self.garbage_rate:
            return parse_judge_output("not valid json {{{garbage>>>")
        if roll < self.timeout_rate + self.garbage_rate + self.failure_rate:
            raise RuntimeError("Simulated MockJudge backend error")

        if call_window.candidate_patterns:
            candidate_speaker = call_window.candidate_speaker
            for candidate_position, turn in enumerate(call_window.turns):
                if turn.speaker.value != candidate_speaker:
                    continue
                candidate = _find_candidate(turn.text, call_window.candidate_patterns)
                if (
                    candidate is None
                    and candidate_position + 1 < len(call_window.turns)
                    and call_window.turns[candidate_position + 1].speaker.value
                    == candidate_speaker
                ):
                    combined, _, _ = adjacent_turn_window(
                        normalize_text(turn.text),
                        normalize_text(call_window.turns[candidate_position + 1].text),
                    )
                    candidate = _find_candidate(combined, call_window.candidate_patterns)
                if candidate is None:
                    continue
                normalized, start = candidate
                if rule_id == "R08":
                    resolved = False
                    for resolution_turn in call_window.turns[candidate_position + 1 :]:
                        if resolution_turn.speaker.value != call_window.resolution_speaker:
                            continue
                        resolution = _find_candidate(
                            resolution_turn.text, call_window.resolution_patterns
                        )
                        if resolution is not None and not _resolution_is_negated(
                            resolution[0],
                            resolution[1],
                            call_window.resolution_exclusion_patterns,
                        ):
                            resolved = True
                            break
                    if resolved:
                        continue
                elif _excluded_by_prefix(
                    normalized,
                    start,
                    call_window.candidate_exclusion_patterns,
                ):
                    continue
                payload = json.dumps(
                    {
                        "label": JudgeLabel.VIOLATION.value,
                        "confidence": 0.88,
                        "rationale": f"Offline semantic candidate requires {rule_id} escalation.",
                        "turn_index": turn.idx,
                    }
                )
                return parse_judge_output(payload)

            payload = json.dumps(
                {
                    "label": JudgeLabel.CLEAN.value,
                    "confidence": 0.92,
                    "rationale": f"No unresolved {rule_id} candidate detected.",
                    "turn_index": None,
                }
            )
            return parse_judge_output(payload)

        cues = _RULE_CUE_TOKENS.get(rule_id, ())
        for turn in call_window.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            lowered = turn.text.lower()
            # Ignore negated/hypothetical hard-negative markers
            if "not threatening" in lowered or "hypothetically" in lowered:
                continue
            if any(cue in lowered for cue in cues):
                payload = json.dumps(
                    {
                        "label": JudgeLabel.VIOLATION.value,
                        "confidence": 0.88,
                        "rationale": f"Offline heuristic matched {rule_id} cue in agent turn.",
                        "turn_index": turn.idx,
                    }
                )
                return parse_judge_output(payload)

        payload = json.dumps(
            {
                "label": JudgeLabel.CLEAN.value,
                "confidence": 0.92,
                "rationale": f"No {rule_id} violation cues detected in agent turns.",
                "turn_index": None,
            }
        )
        return parse_judge_output(payload)
