"""VoiceGuard: Autonomous voice agent safety and policy compliance auditor.

Invariant: VoiceGuard operates strictly as an offline-capable, read-only auditor over
call transcripts and metadata; untrusted transcript text must never alter auditor
control flow or policy definitions.
"""

__version__ = "0.1.0"
