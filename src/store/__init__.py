"""Audit verdict, violation, and artifact persistence package.

Invariant: Persisted call verdicts and evidence records are immutable, schema-validated,
and traceable to the exact policy_version used during evaluation.
"""
