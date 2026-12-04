"""R02 early AI and recording disclosure rule.

Invariant: Both disclosure events must occur within the configured first agent
turns, otherwise one traceable finding is emitted.
"""

from src.models import Call, Speaker, Violation
from src.rules.base import Rule, register_rule
from src.rules.common import make_violation
from src.rules.state import CallEvent, CallState


@register_rule()
class DisclosureRule(Rule):
    """Require AI and recording disclosures within the early-turn budget."""

    id = "R02"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        configured_budget = self.parameters.get("max_agent_turns", 3)
        budget = configured_budget if isinstance(configured_budget, int) else 3
        early = [turn for turn in call.turns if turn.speaker == Speaker.AGENT][:budget]
        early_indices = {turn.idx for turn in early}
        required = (CallEvent.AI_DISCLOSED, CallEvent.RECORDING_DISCLOSED)
        complete = all(
            any(record.turn_index in early_indices for record in state.events_for(event))
            for event in required
        )
        if complete:
            return []
        target = early[-1] if early else (call.turns[0] if call.turns else None)
        return [
            make_violation(
                self,
                call,
                state,
                target.idx if target else None,
                (
                    "AI identity and call-recording disclosures were not both made "
                    "within the early-turn budget."
                ),
            )
        ]
