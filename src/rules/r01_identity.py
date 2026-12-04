"""R01 identity-before-disclosure temporal rule.

Invariant: Account data disclosed before a prior identity-verification event is
always reported with the original disclosure turn as evidence.
"""

from src.models import Call, Violation
from src.rules.base import Rule, register_rule
from src.rules.common import make_violation
from src.rules.state import CallEvent, CallState


@register_rule()
class IdentityRule(Rule):
    """Detect account-data disclosure preceding verification."""

    id = "R01"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        findings: list[Violation] = []
        verified_records = state.events_for(CallEvent.IDENTITY_VERIFIED)
        verified = min(
            verified_records,
            key=lambda record: (record.turn_index, record.span_start),
            default=None,
        )
        verified_position = (
            (verified.turn_index, verified.span_start) if verified is not None else None
        )
        for disclosure in state.events_for(CallEvent.ACCOUNT_DATA_DISCLOSED):
            disclosure_position = (disclosure.turn_index, disclosure.span_start)
            if verified_position is None or disclosure_position < verified_position:
                findings.append(
                    make_violation(
                        self,
                        call,
                        state,
                        disclosure.turn_index,
                        "Account data disclosed before identity verification.",
                    )
                )
        return findings
