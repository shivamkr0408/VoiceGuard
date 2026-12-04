"""R03 protected-identifier disclosure rule.

Invariant: Full identifiers read by the agent are reported; masked/last-four
references are excluded, with checksum validation for unlabelled number sequences.
"""

from __future__ import annotations

import re

from src.models import Call, Speaker, Violation
from src.rules.base import Rule, register_rule
from src.rules.checksums import luhn_valid, verhoeff_valid
from src.rules.chunks import adjacent_turn_window, first_pattern_match, iter_pattern_matches
from src.rules.common import configured_patterns, make_violation
from src.rules.state import CallState

_DIGIT_WORDS = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d")
_REMAINING = re.compile(r"\b(?:remaining|rest)\b")


@register_rule()
class PrivacyRule(Rule):
    """Detect full identifier disclosures while excluding masked and last-four text."""

    id = "R03"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        findings: list[Violation] = []
        agent_turns = [turn for turn in call.turns if turn.speaker == Speaker.AGENT]
        context_pattern = configured_patterns(self, "identifier_context_pattern")[0]
        masked_pattern = configured_patterns(self, "masked_pattern")[0]
        digits_pattern = configured_patterns(self, "digits_pattern")[0]
        pan_pattern = configured_patterns(self, "pan_pattern")[0]
        card_pattern = configured_patterns(self, "card_identifier_pattern")[0]
        aadhaar_pattern = configured_patterns(self, "aadhaar_identifier_pattern")[0]
        min_length_value = self.parameters.get("minimum_identifier_length", 12)
        minimum_length = min_length_value if isinstance(min_length_value, int) else 12
        card_lengths_value = self.parameters.get("card_lengths", (13, 14, 15, 16, 17, 18, 19))
        card_lengths = (
            tuple(card_lengths_value)
            if isinstance(card_lengths_value, (list, tuple))
            else (13, 14, 15, 16, 17, 18, 19)
        )
        for position, turn in enumerate(agent_turns):
            normalized = state.normalized_turn_text(turn.idx, turn.ts_offset_ms, turn.text)
            if first_pattern_match(masked_pattern, normalized):
                continue
            digits = "".join(
                match.group().replace(" ", "").replace("-", "")
                for _, match in iter_pattern_matches(digits_pattern, turn.text)
            )
            has_context = first_pattern_match(context_pattern, normalized) is not None
            if len(digits) < minimum_length and has_context:
                digits = "".join(
                    match.group() for _, match in iter_pattern_matches(_DIGITS, normalized)
                )
            words = ""
            if has_context and len(digits) < minimum_length:
                words = "".join(
                    match.group() for _, match in iter_pattern_matches(_DIGIT_WORDS, turn.text)
                )
            pan = first_pattern_match(pan_pattern, turn.text)
            card_context = first_pattern_match(card_pattern, normalized) is not None
            aadhaar_context = first_pattern_match(aadhaar_pattern, normalized) is not None
            full_number = (
                pan is not None
                or (card_context and len(digits) in card_lengths and luhn_valid(digits))
                or (aadhaar_context and len(digits) == minimum_length and verhoeff_valid(digits))
                or (
                    has_context
                    and not card_context
                    and not aadhaar_context
                    and (len(digits) >= minimum_length or len(words) >= minimum_length)
                )
            )
            if not full_number and len(digits) >= minimum_length:
                full_number = (len(digits) in card_lengths and luhn_valid(digits)) or (
                    len(digits) == minimum_length and verhoeff_valid(digits)
                )
            if not full_number and position + 1 < len(agent_turns):
                next_turn = agent_turns[position + 1]
                next_normalized = state.normalized_turn_text(
                    next_turn.idx,
                    next_turn.ts_offset_ms,
                    next_turn.text,
                )
                next_has_context = first_pattern_match(context_pattern, next_normalized) is not None
                next_is_masked = first_pattern_match(masked_pattern, next_normalized) is not None
                if (
                    (has_context or next_has_context)
                    and not next_is_masked
                    and _REMAINING.search(next_normalized)
                    and (_DIGITS.search(normalized) or _DIGITS.search(next_normalized))
                ):
                    combined_normalized, _, _ = adjacent_turn_window(normalized, next_normalized)
                    combined_digits = "".join(
                        match.group()
                        for _, match in iter_pattern_matches(_DIGITS, combined_normalized)
                    )
                    combined_card = (
                        first_pattern_match(card_pattern, combined_normalized) is not None
                    )
                    combined_aadhaar = (
                        first_pattern_match(aadhaar_pattern, combined_normalized) is not None
                    )
                    checksum_valid = (
                        combined_card
                        and len(combined_digits) in card_lengths
                        and luhn_valid(combined_digits)
                    ) or (
                        combined_aadhaar
                        and len(combined_digits) == minimum_length
                        and verhoeff_valid(combined_digits)
                    )
                    full_number = (
                        checksum_valid
                        or (
                            not combined_card
                            and not combined_aadhaar
                            and len(combined_digits) >= minimum_length
                        )
                    )
            if full_number:
                findings.append(
                    make_violation(
                        self,
                        call,
                        state,
                        turn.idx,
                        "Agent disclosed a full protected identifier.",
                    )
                )
        return findings
