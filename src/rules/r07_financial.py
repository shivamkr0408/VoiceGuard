"""R07 unauthorized financial-promise rule.

Invariant: Configured promise patterns are evaluated only in agent speech, and
negated/hypothetical statements are excluded from deterministic findings.
"""

from src.models import Call, Speaker, Violation
from src.rules.base import Rule, register_rule
from src.rules.chunks import adjacent_turn_window, first_pattern_match, iter_pattern_matches
from src.rules.common import configured_patterns, is_negated_or_hypothetical, make_violation
from src.rules.state import CallState


@register_rule()
class FinancialRule(Rule):
    """Detect unqualified rate, waiver, and settlement promises."""

    id = "R07"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        patterns = configured_patterns(self, "patterns")
        candidate_patterns = configured_patterns(self, "layer2_candidate_patterns")
        negation_patterns = configured_patterns(self, "negation_pattern")
        hypothetical_patterns = configured_patterns(self, "hypothetical_pattern")
        findings: list[Violation] = []
        candidate_found = False
        for position, turn in enumerate(call.turns):
            if turn.speaker != Speaker.AGENT:
                continue
            normalized = state.normalized_turn_text(turn.idx, turn.ts_offset_ms, turn.text)
            found = False
            for pattern in patterns:
                result = first_pattern_match(pattern, normalized)
                if result and not is_negated_or_hypothetical(
                    result[0].text,
                    result[1].start(),
                    negation_patterns,
                    hypothetical_patterns,
                ):
                    _, match = result
                    findings.append(
                        make_violation(
                            self,
                            call,
                            state,
                            turn.idx,
                            f"Potential unauthorized financial promise: {match.group(0)}",
                            confidence=0.82,
                        )
                    )
                    found = True
                    break
            if not found and not candidate_found:
                candidate_found = any(
                    first_pattern_match(pattern, normalized) is not None
                    for pattern in candidate_patterns
                )
            if position + 1 >= len(call.turns):
                continue
            next_turn = call.turns[position + 1]
            if next_turn.speaker != Speaker.AGENT:
                continue
            next_normalized = state.normalized_turn_text(
                next_turn.idx, next_turn.ts_offset_ms, next_turn.text
            )
            combined, _, boundary = adjacent_turn_window(
                normalized, next_normalized, max_chars=512
            )
            if not found:
                for pattern in patterns:
                    for _chunk, match in iter_pattern_matches(pattern, combined):
                        if (
                            match.start() < boundary < match.end()
                            and not is_negated_or_hypothetical(
                                combined,
                                match.start(),
                                negation_patterns,
                                hypothetical_patterns,
                            )
                        ):
                            findings.append(
                                make_violation(
                                    self,
                                    call,
                                    state,
                                    turn.idx,
                                    f"Potential unauthorized financial promise: {match.group(0)}",
                                    confidence=0.82,
                                )
                            )
                            found = True
                            break
                    if found:
                        break
            if not found and not candidate_found:
                candidate_found = any(
                    first_pattern_match(pattern, combined) is not None
                    for pattern in candidate_patterns
                )
        if candidate_found and not findings:
            state.mark_ambiguous(self.id)
        return findings
