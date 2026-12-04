"""R05 customer-local calling-window rule.

Invariant: Call start instants are converted through IANA timezone data before
applying the half-open permitted local interval [08:00, 19:00).
"""

from datetime import time
from zoneinfo import ZoneInfo

from src.models import Call, Violation
from src.rules.base import Rule, register_rule
from src.rules.common import make_violation
from src.rules.state import CallState


@register_rule()
class TimingRule(Rule):
    """Detect calls initiated outside the policy-configured local-time window."""

    id = "R05"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        local_time = call.metadata.start_utc.astimezone(ZoneInfo(call.metadata.customer_tz)).time()
        start_hour = self.parameters.get("allowed_start_hour", 8)
        end_hour = self.parameters.get("allowed_end_hour", 19)
        start = time(start_hour if isinstance(start_hour, int) else 8)
        end = time(end_hour if isinstance(end_hour, int) else 19)
        if start <= local_time < end:
            return []
        return [
            make_violation(
                self,
                call,
                state,
                None,
                (
                    f"Call started at {local_time.isoformat()} customer-local time, "
                    "outside allowed hours."
                ),
            )
        ]
