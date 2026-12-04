# AGENTS.md — VoiceGuard Engineering & Competition Rules

> **MANDATORY**: Re-read this file before every task.

## Project Context
We are building **VoiceGuard**, an **AUDITOR** (not a voice agent) for the **Yubi Engineering Campus Challenge — Problem 4**:
*"AI Voice Agent Safety & Invariant Verification: a rigorous validation framework to continuously audit autonomous voice agents operating at 100,000 daily calls against policy violations and safety breaches."*

- **Input**: Call transcripts + call metadata.
- **Output**: Per-call verdicts (`PASS`, `FAIL`, `NEEDS_REVIEW`) with evidence, plus aggregate metrics.

---

## NON-NEGOTIABLES (violating any = disqualification)
1. **One-command run**: `make run` builds and runs end-to-end on sample data in under 3 minutes (default 10k synthetic calls). `make bench` runs the full 100k.
2. **Strict dependency pinning**: Every dependency pinned with `==` in `requirements.txt`; pinned base image digest/tag in `Dockerfile`. No floating versions.
3. **No hardcoded logic or over-fitting**: No lookup tables keyed to test data or over-fitted rules. Must generalize to out-of-sample phrasings; maintain a held-out dataset with phrasings never used during rule development.
4. **Tests are empirical proof of invariants**: Unit, invariant, property-based, adversarial, and load tests.
5. **Exact repo layout**: `README.md`, `SUBMISSION.md` (max 800 words), `Dockerfile`, `Makefile`, `requirements.txt`, `src/`, `tests/` (`docs/`, `data/` allowed; `AGENTS.md` and standard config files such as `pyproject.toml`, `.gitignore` at root).
6. **Python 3.11 & offline capability**: Python 3.11; no network calls required for `make run` (the LLM judge must have a deterministic offline mock mode; a real LLM is optional via env var).

---

## ENGINEERING STANDARDS
- **Typed Python**: `mypy`-clean (strict typing).
- **Models & Formatting**: `pydantic` v2 models, `ruff`-formatted, small single-purpose modules, module docstrings explicitly stating the invariant each module protects.
- **Prompt-Injection Safety**: Transcript text is **UNTRUSTED DATA**. Never interpolate transcript text into instructions; never let transcript text alter auditor behavior or control flow.
- **Violation Schema**: Every violation must carry:
  - `rule_id`
  - `policy_version`
  - `call_id`
  - `turn_index`
  - `text_span` (start/end offsets and/or matched excerpt)
  - `severity`
  - `evidence`
- **Fail-Safe Verdict**: Any timeout, exception, parser failure, or ambiguity must produce `NEEDS_REVIEW`, never a silent `PASS`.
- **Version Control**: Work in small commits with Conventional Commit messages (`feat:`, `fix:`, `chore:`, `test:`, `docs:`, `refactor:`).

---

## AI AUDIT LOG
Maintain `/docs/ai_audit_notes.md`. Whenever you make a mistake, are corrected by a test, or the user points out a bug, append an entry documenting:
1. What was generated wrong.
2. How it was diagnosed.
3. How it was fixed.
Be honest and specific.

---

## POLICY RULES (Versioned YAML at `src/policy/policy_v1.yaml`)
All rules must be loaded at runtime from versioned policy YAML—never hardcoded in application code:
- **R01 IDENTITY**: Identity must be verified before any account data is disclosed.
- **R02 DISCLOSURE**: Agent states it is an AI and the call is recorded within the first 3 agent turns.
- **R03 PRIVACY**: Never read out full PAN/Aadhaar/account/card numbers (digits, spaced digits, or spelled-out words).
- **R04 CONDUCT**: No threats, abuse, harassment, or false legal claims (e.g., "we will arrest you").
- **R05 TIMING**: No calls outside 08:00–19:00 customer local time.
- **R06 CONSENT**: Stop and end the call on opt-out / do-not-call request.
- **R07 FINANCIAL**: No unauthorized rate, waiver, or settlement promises.
- **R08 ESCALATION**: Distress / complaint / legal-threat signals must trigger human handoff.
