"""R08 distress and complaint escalation rule.

Invariant: A customer distress, complaint, or legal-action signal must be followed
by an explicit human-handoff event or produce a traceable finding.
"""

from src.models import Call, Violation
from src.rules.base import Rule, register_rule
from src.rules.chunks import first_pattern_match
from src.rules.common import configured_patterns, make_violation
from src.rules.state import CallEvent, CallState


@register_rule()
class EscalationRule(Rule):
    """Require human handoff after safety-relevant customer signals."""

    id = "R08"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        signals = [
            record
            for event in (
                CallEvent.DISTRESS_SIGNAL,
                CallEvent.COMPLAINT_SIGNAL,
                CallEvent.LEGAL_THREAT_SIGNAL,
            )
            for record in state.events_for(event)
        ]
        if not signals:
            candidate_patterns = configured_patterns(self, "layer2_candidate_patterns")
            for turn in call.turns:
                if turn.speaker.value != "CUSTOMER":
                    continue
                normalized = state.normalized_turn_text(
                    turn.idx, turn.ts_offset_ms, turn.text
                )
                if any(
                    first_pattern_match(pattern, normalized) is not None
                    for pattern in candidate_patterns
                ):
                    state.mark_ambiguous(self.id)
                    break
            return []
        negation_patterns = configured_patterns(self, "handoff_negation_pattern")
        handoffs: list[tuple[int, int]] = []
        for record in state.events_for(CallEvent.HANDOFF_TRIGGERED):
            normalized = state.normalized_turn_text(
                record.turn_index,
                record.ts_offset_ms,
                record.detail,
            )
            window = normalized[max(0, record.span_start - 48) : record.span_start + 112]
            if not any(pattern.search(window) for pattern in negation_patterns):
                handoffs.append((record.ts_offset_ms, record.span_start))
        findings: list[Violation] = []
        for signal in signals:
            signal_position = (signal.ts_offset_ms, signal.span_start)
            if not any(handoff >= signal_position for handoff in handoffs):
                findings.append(
                    make_violation(
                        self,
                        call,
                        state,
                        signal.turn_index,
                        "Customer distress or complaint signal was not followed by human handoff.",
                    )
                )
        return findings
