"""End-to-end call auditing pipeline orchestration package.

Invariant: Any timeout, exception, parser error, or unresolved ambiguity in evaluating
a call fails safe to NEEDS_REVIEW and never emits a silent PASS.
"""
