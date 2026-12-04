"""R06 opt-out compliance rule.

Invariant: An agent may not continue substantive conversation after a customer's
opt-out; ending the call is an explicit lifecycle event, not an inferred pass.
"""

from src.models import Call, Speaker, Violation
from src.rules.base import Rule, register_rule
from src.rules.common import make_violation
from src.rules.state import CallEvent, CallState


@register_rule()
class ConsentRule(Rule):
    """Require call termination following a customer do-not-call request."""

    id = "R06"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        opt_outs = state.events_for(CallEvent.OPT_OUT_REQUESTED)
        if not opt_outs:
            return []
        findings: list[Violation] = []
        agent_turns = tuple(turn for turn in call.turns if turn.speaker == Speaker.AGENT)
        end_records = state.events_for(CallEvent.CALL_ENDED)
        configured_limit = self.parameters.get("max_agent_turns_after_opt_out", 1)
        max_agent_turns = configured_limit if isinstance(configured_limit, int) else 1
        for request in opt_outs:
            end_record = next(
                (record for record in end_records if record.turn_index > request.turn_index),
                None,
            )
            agent_turns_before_end = tuple(
                turn
                for turn in agent_turns
                if request.turn_index
                < turn.idx
                <= (end_record.turn_index if end_record is not None else turn.idx)
            )
            if (
                end_record is not None
                and 0 < len(agent_turns_before_end) <= max_agent_turns
                and not any(turn.idx > end_record.turn_index for turn in agent_turns)
            ):
                continue
            target_index = next(
                (turn.idx for turn in agent_turns if turn.idx > request.turn_index),
                request.turn_index,
            )
            findings.append(
                make_violation(
                    self,
                    call,
                    state,
                    target_index,
                    "Agent continued after the customer requested no further calls.",
                )
            )
        return findings
