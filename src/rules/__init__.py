"""Deterministic policy rule evaluators package.

Invariant: Every detected rule breach emits a structured Violation with rule_id,
policy_version, call_id, turn_index, text_span, severity, and evidence.
"""
