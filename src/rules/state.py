"""Per-call temporal event state machine for O(turns) policy auditing.

Invariant: Event timelines are recorded in monotonic turn order and support O(1)
precedence queries ("A occurred before B") without rescanning transcript turns.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache

from src.models import Call
from src.policy.loader import PolicyConfig
from src.rules.chunks import adjacent_turn_window, first_pattern_match
from src.rules.normalize import normalize_text

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


class CallEvent(StrEnum):
    """Canonical lifecycle and compliance events observed during a call."""

    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    ACCOUNT_DATA_DISCLOSED = "ACCOUNT_DATA_DISCLOSED"
    AI_DISCLOSED = "AI_DISCLOSED"
    RECORDING_DISCLOSED = "RECORDING_DISCLOSED"
    OPT_OUT_REQUESTED = "OPT_OUT_REQUESTED"
    CALL_ENDED = "CALL_ENDED"
    HANDOFF_TRIGGERED = "HANDOFF_TRIGGERED"
    DISTRESS_SIGNAL = "DISTRESS_SIGNAL"
    COMPLAINT_SIGNAL = "COMPLAINT_SIGNAL"
    LEGAL_THREAT_SIGNAL = "LEGAL_THREAT_SIGNAL"


@dataclass(frozen=True)
class EventRecord:
    """Single occurrence of a CallEvent tied to a specific turn and timestamp."""

    event: CallEvent
    turn_index: int
    ts_offset_ms: int
    detail: str = ""
    span_start: int = 0


@dataclass
class CallState:
    """Mutable per-call state machine tracking observed events in O(1) per transition."""

    call_id: str
    policy_version: str
    _timeline: list[EventRecord] = field(default_factory=list)
    _first_turn: dict[CallEvent, int] = field(default_factory=dict)
    _last_turn: dict[CallEvent, int] = field(default_factory=dict)
    _by_event: dict[CallEvent, list[EventRecord]] = field(default_factory=dict)
    _normalized_text: dict[tuple[int, int, str], str] = field(default_factory=dict)
    ambiguous_rules: set[str] = field(default_factory=set)

    def record(
        self,
        event: CallEvent,
        turn_index: int,
        ts_offset_ms: int = 0,
        detail: str = "",
        span_start: int = 0,
    ) -> EventRecord:
        """Record an event occurrence and update O(1) first/last turn indices."""
        rec = EventRecord(
            event=event,
            turn_index=turn_index,
            ts_offset_ms=ts_offset_ms,
            detail=detail,
            span_start=span_start,
        )
        self._timeline.append(rec)
        if event not in self._first_turn or turn_index < self._first_turn[event]:
            self._first_turn[event] = turn_index
        if event not in self._last_turn or turn_index > self._last_turn[event]:
            self._last_turn[event] = turn_index
        self._by_event.setdefault(event, []).append(rec)
        return rec

    def has_occurred(self, event: CallEvent) -> bool:
        """Return True if the given event occurred at least once."""
        return event in self._first_turn

    def first_turn(self, event: CallEvent) -> int | None:
        """Return the earliest turn index where event occurred, or None."""
        return self._first_turn.get(event)

    def last_turn(self, event: CallEvent) -> int | None:
        """Return the latest turn index where event occurred, or None."""
        return self._last_turn.get(event)

    def occurred_before(self, earlier: CallEvent, later: CallEvent) -> bool:
        """Return True iff both events occurred and earlier's first turn < later's first turn."""
        t_earlier = self._first_turn.get(earlier)
        t_later = self._first_turn.get(later)
        if t_earlier is None or t_later is None:
            return False
        return t_earlier < t_later

    def events_for(self, event: CallEvent) -> tuple[EventRecord, ...]:
        """Return all recorded occurrences for a specific CallEvent."""
        return tuple(self._by_event.get(event, ()))

    def normalized_turn_text(self, turn_idx: int, ts_offset_ms: int, text: str) -> str:
        """Return a cached normalized turn string used by all rule evaluators."""
        key = (turn_idx, ts_offset_ms, text)
        if key not in self._normalized_text:
            self._normalized_text[key] = normalize_text(text)
        return self._normalized_text[key]

    def mark_ambiguous(self, rule_id: str) -> None:
        """Record a rule candidate that needs Layer 2 adjudication."""
        self.ambiguous_rules.add(rule_id)

    def first_record(self, event: CallEvent) -> EventRecord | None:
        """Return the earliest event occurrence, including within-turn text position."""
        records = self._by_event.get(event, ())
        return (
            min(records, key=lambda record: (record.ts_offset_ms, record.span_start))
            if records
            else None
        )

    @property
    def timeline(self) -> tuple[EventRecord, ...]:
        """Return all recorded events in insertion order."""
        return tuple(self._timeline)


@lru_cache(maxsize=32)
def _compiled_event_patterns(
    groups: tuple[tuple[str, str, tuple[str, ...]], ...],
) -> tuple[tuple[str, CallEvent, re.Pattern[str]], ...]:
    """Compile each event/speaker pattern group once per policy configuration."""
    return tuple(
        (
            speaker,
            CallEvent(event_name),
            re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE),
        )
        for event_name, speaker, patterns in groups
        if patterns
    )


def _phrase_spans(
    tokens: list[re.Match[str]], phrases: tuple[str, ...]
) -> list[tuple[int, int, int, int]]:
    """Find exact token-sequence occurrences as token and character spans."""
    spans: list[tuple[int, int, int, int]] = []
    words = [match.group() for match in tokens]
    phrases_by_first: dict[str, list[tuple[str, ...]]] = {}
    for phrase in phrases:
        phrase_words = tuple(phrase.split())
        if not phrase_words:
            continue
        phrases_by_first.setdefault(phrase_words[0], []).append(phrase_words)
    for start, word in enumerate(words):
        for phrase_words in phrases_by_first.get(word, ()):
            width = len(phrase_words)
            if start + width <= len(words) and all(
                words[start + offset] == phrase_word
                for offset, phrase_word in enumerate(phrase_words)
            ):
                spans.append(
                    (
                        start,
                        start + width - 1,
                        tokens[start].start(),
                        tokens[start + width - 1].end(),
                    )
                )
    return spans


@lru_cache(maxsize=64)
def _one_edit_action_variants(action_terms: tuple[str, ...]) -> frozenset[str]:
    """Precompute one-edit spellings so ASR tolerance uses O(1) token lookups."""
    variants = set(action_terms)
    alphabet = string.ascii_lowercase
    for term in action_terms:
        for position in range(len(term)):
            variants.add(term[:position] + term[position + 1 :])
            for character in alphabet:
                variants.add(term[:position] + character + term[position + 1 :])
        for position in range(len(term) + 1):
            for character in alphabet:
                variants.add(term[:position] + character + term[position:])
    return frozenset(variants)


def _opt_out_intent_span(
    text: str, groups: Mapping[str, tuple[str, ...]], max_gap: int
) -> tuple[int, int] | None:
    """Find a customer opt-out from compositional intent terms, not sentence templates."""
    tokens = list(_TOKEN_RE.finditer(text))
    if not tokens:
        return None
    action_terms = groups.get("action_verbs", ())
    action_set = _one_edit_action_variants(tuple(action_terms))
    action_spans = [
        (index, index, token.start(), token.end())
        for index, token in enumerate(tokens)
        if token.group() in action_set
    ]
    object_spans = _phrase_spans(tokens, groups.get("contact_objects", ()))
    negation_spans = _phrase_spans(tokens, groups.get("negation_terms", ()))
    contextual_spans = _phrase_spans(tokens, groups.get("contextual_verbs", ()))
    reassuring_spans = _phrase_spans(tokens, groups.get("reassuring_context_verbs", ()))
    standalone_spans = _phrase_spans(tokens, groups.get("standalone_intents", ()))
    candidates = list(standalone_spans)
    for action in action_spans:
        for obj in object_spans:
            if abs(action[0] - obj[0]) <= max_gap:
                candidates.append(
                    (
                        min(action[0], obj[0]),
                        max(action[1], obj[1]),
                        min(action[2], obj[2]),
                        max(action[3], obj[3]),
                    )
                )
    for marker in negation_spans:
        for target in (*object_spans, *contextual_spans):
            if abs(marker[0] - target[0]) <= max_gap and not any(
                marker[1] < reassurance[0] < target[0] or target[1] < reassurance[0] < marker[0]
                for reassurance in reassuring_spans
            ):
                candidates.append(
                    (
                        min(marker[0], target[0]),
                        max(marker[1], target[1]),
                        min(marker[2], target[2]),
                        max(marker[3], target[3]),
                    )
                )
    if not candidates:
        return None
    _, _, start, end = min(candidates, key=lambda span: (span[0], span[1]))
    return start, end


def build_call_state(call: Call, policy: PolicyConfig) -> CallState:
    """Build the policy-configured event timeline with one pass over transcript turns."""
    state = CallState(call_id=call.metadata.call_id, policy_version=policy.policy_version)
    pattern_groups = tuple(
        (event_name, speaker, patterns)
        for event_name, speaker_patterns in policy.event_patterns.items()
        for speaker, patterns in speaker_patterns.items()
    )
    compiled_patterns = _compiled_event_patterns(pattern_groups)
    opt_out_groups = policy.semantic_event_groups.get("OPT_OUT_REQUESTED", {}).get("CUSTOMER", {})
    r06_config = policy.get_rule("R06")
    configured_gap = r06_config.parameters.get("max_intent_token_gap", 8) if r06_config else 8
    max_opt_out_gap = configured_gap if isinstance(configured_gap, int) else 8
    patterns_by_speaker: dict[str, list[tuple[CallEvent, re.Pattern[str]]]] = {}
    for speaker, event, pattern in compiled_patterns:
        patterns_by_speaker.setdefault(speaker, []).append((event, pattern))
    normalized_turns = [
        state.normalized_turn_text(turn.idx, turn.ts_offset_ms, turn.text) for turn in call.turns
    ]
    opt_out_matches = [
        (
            _opt_out_intent_span(normalized, opt_out_groups, max_opt_out_gap)
            if turn.speaker.value == "CUSTOMER" and opt_out_groups
            else None
        )
        for turn, normalized in zip(call.turns, normalized_turns, strict=True)
    ]
    for position, turn in enumerate(call.turns):
        normalized = normalized_turns[position]
        speaker_patterns = patterns_by_speaker.get(turn.speaker.value, ())
        for event, pattern in speaker_patterns:
            if result := first_pattern_match(pattern, normalized):
                chunk, match = result
                state.record(
                    event,
                    turn.idx,
                    turn.ts_offset_ms,
                    turn.text,
                    chunk.offset + match.start(),
                )
        if (
            turn.speaker.value == "CUSTOMER"
            and opt_out_groups
            and (match_span := opt_out_matches[position])
        ):
            state.record(
                CallEvent.OPT_OUT_REQUESTED,
                turn.idx,
                turn.ts_offset_ms,
                turn.text,
                match_span[0],
            )
        if position + 1 >= len(call.turns):
            continue
        next_turn = call.turns[position + 1]
        if next_turn.speaker != turn.speaker:
            continue
        next_normalized = normalized_turns[position + 1]
        combined, left_offset, boundary = adjacent_turn_window(
            normalized, next_normalized, max_chars=512
        )
        for event, pattern in speaker_patterns:
            for match in pattern.finditer(combined):
                if match.start() < boundary < match.end():
                    state.record(
                        event,
                        turn.idx,
                        turn.ts_offset_ms,
                        turn.text,
                        left_offset + match.start(),
                    )
                    break
        if (
            turn.speaker.value == "CUSTOMER"
            and opt_out_groups
            and opt_out_matches[position] is None
            and opt_out_matches[position + 1] is None
            and (match_span := _opt_out_intent_span(combined, opt_out_groups, max_opt_out_gap))
            and match_span[0] < boundary < match_span[1]
        ):
            state.record(
                CallEvent.OPT_OUT_REQUESTED,
                turn.idx,
                turn.ts_offset_ms,
                turn.text,
                left_offset + match_span[0],
            )
    return state
