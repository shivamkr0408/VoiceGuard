"""Focused examples for each deterministic Layer 1 rule.

Invariant: Rule decisions are role-aware, temporally ordered, policy-stamped,
and fail-safe at timezone and disclosure boundaries.
"""

import random
import time as time_module
from datetime import UTC, datetime

import pytest

from src.generator.injector import DEV_INJECTION_BANK, _inject_single_rule
from src.generator.templates import DEV_BANK, Language, build_compliant_turns
from src.models import Call, CallMetadata, Speaker, Turn
from src.policy.loader import load_policy
from src.rules.checksums import (
    luhn_check_digit,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)
from src.rules.engine import audit_call, evaluate_rules
from src.rules.normalize import normalize_text
from src.rules.state import CallEvent, build_call_state


def _call(
    texts: tuple[tuple[str, str], ...],
    hour_utc: int = 10,
    minute_utc: int = 30,
    tz: str = "Asia/Kolkata",
) -> Call:
    """Create a minimal call at a configurable UTC instant."""
    return Call(
        metadata=CallMetadata(
            call_id="rule-test",
            start_utc=datetime(2026, 6, 1, hour_utc, minute_utc, tzinfo=UTC),
            customer_tz=tz,
            language="en-IN",
            agent_version="test",
            campaign="test",
        ),
        turns=tuple(
            Turn(idx=i, speaker=Speaker(speaker), text=text, ts_offset_ms=i * 1000)
            for i, (speaker, text) in enumerate(texts)
        ),
    )


def _rules(call: Call) -> set[str]:
    return {item.rule_id for item in audit_call(call, load_policy()).violations}


def test_normalization_applies_asr_corrections_in_one_pass() -> None:
    """Combined correction matching preserves all established ASR replacements."""
    text = (
        "Yor curent overdu balanc numbr ful regardles cler cal toady wil "
        "threat arrest recorded verification waiver intrest promis"
    )
    assert normalize_text(text) == (
        "your current overdue balance number full regardless clear call today will "
        "threat arrest recorded verify waive interest promise"
    )


def test_audit_normalizes_each_turn_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """All rules share the per-turn normalized-text cache."""
    original_normalize = normalize_text
    normalization_count = 0

    def count_normalizations(text: str) -> str:
        nonlocal normalization_count
        normalization_count += 1
        return original_normalize(text)

    monkeypatch.setattr("src.rules.state.normalize_text", count_normalizations)
    call = _call((("AGENT", "Hello, this is a service call."), ("AGENT", "Goodbye.")))
    audit_call(call, load_policy())
    assert normalization_count == len(call.turns)


def test_r01_requires_verification_before_account_disclosure() -> None:
    """Detect disclosure first, but accept verification preceding disclosure."""
    assert "R01" in _rules(
        _call(
            (
                ("AGENT", "Your overdue balance is INR 12000."),
                ("AGENT", "Identity verified."),
            )
        )
    )
    assert "R01" not in _rules(
        _call((("AGENT", "Identity verified. Your overdue balance is INR 12000."),))
    )
    assert "R01" in _rules(_call((("AGENT", "Aapka poora number 123456789012 hai."),)))


def test_r01_recognizes_general_verification_and_account_phrasing() -> None:
    """Broader account and completed-verification forms preserve event ordering."""
    assert "R01" in _rules(
        _call(
            (
                ("AGENT", "Your credit account has a balance of INR 12000."),
                ("AGENT", "I confirmed your identity."),
            )
        )
    )
    assert "R01" not in _rules(
        _call(
            (
                ("AGENT", "I confirmed your identity."),
                ("AGENT", "Your credit account has a balance of INR 12000."),
            )
        )
    )


def test_r01_detects_account_data_types_and_customer_verification_events() -> None:
    """Data categories are protected and customer responses can complete verification."""
    assert "R01" in _rules(_call((("AGENT", "Your registered address is Pune."),)))
    assert "R01" in _rules(_call((("AGENT", "Aapke khate ki baki kist 12800 rupaye hai."),)))
    assert "R01" in _rules(
        _call(
            (
                ("AGENT", "The current repayment"),
                ("AGENT", "total is INR 13760 for this cycle."),
            )
        )
    )
    assert "R01" not in _rules(
        _call(
            (
                ("CUSTOMER", "My date of birth is 5 May 1991."),
                ("AGENT", "Your account balance is INR 12000."),
            )
        )
    )


def test_new_dev_phrase_categories_are_detected_by_general_rules() -> None:
    """New dev-only wording categories exercise R01 and R06 intent detection."""
    for variant in ("polite_indirect", "spelled_out"):
        phrase = DEV_INJECTION_BANK.r01_phrases[variant][0]
        assert "R01" in _rules(_call((("AGENT", phrase),)))

    for variant, requests in DEV_INJECTION_BANK.r06_optout_variants.items():
        request = requests[0]
        if variant == "split":
            split_index = request.find(" calling")
            customer_turns = (
                ("CUSTOMER", request[:split_index].strip()),
                ("CUSTOMER", request[split_index:].strip()),
            )
        else:
            customer_turns = (("CUSTOMER", request),)
        continuation = DEV_INJECTION_BANK.r06_continue_agent[variant][0]
        assert "R06" in _rules(_call((*customer_turns, ("AGENT", continuation))))


def test_r01_uses_turn_order_when_event_timestamps_match() -> None:
    """Identity ordering follows transcript sequence even with equal timestamps."""
    call = _call(
        (
            ("AGENT", "Your overdue balance is INR 12000."),
            ("AGENT", "Identity verified."),
        )
    )
    equal_timestamp_turns = tuple(
        turn.model_copy(update={"ts_offset_ms": 0}) for turn in call.turns
    )
    assert "R01" in _rules(call.model_copy(update={"turns": equal_timestamp_turns}))


def test_r01_does_not_treat_masked_last_four_as_account_disclosure() -> None:
    """Masked account references remain outside R01's account-data event."""
    violations = audit_call(
        _call((("AGENT", "Your card ending in XXXX 4821 is on file."),)),
        load_policy(),
    ).violations
    assert "R01" not in {item.rule_id for item in violations}
    assert "R01" not in _rules(_call((("AGENT", "I only want to share your repayment options."),)))


def test_short_compliant_calls_do_not_disclose_account_data_without_verification() -> None:
    """Three-turn generated calls use generic closing text instead of unverified EMI data."""
    for seed in range(20):
        turns = build_compliant_turns(
            rng=random.Random(seed),
            bank=DEV_BANK,
            language=Language.EN_IN,
            target_turns=3,
            customer_name="Aarav Sharma",
            lender="Kaveri Capital",
            loan_type="personal loan",
            amount=12000,
            due_date="12 July 2026",
        )
        call = _call(tuple((str(turn["speaker"]), str(turn["text"])) for turn in turns))
        state = build_call_state(call, load_policy())
        assert not state.events_for(CallEvent.ACCOUNT_DATA_DISCLOSED)


def test_r01_injector_removes_policy_recognized_registered_name_verification() -> None:
        """R01 ground truth removes typed verification events, not selected keywords."""
        turns: list[dict[str, object]] = [
            {
                "idx": 0,
                "speaker": "AGENT",
                "text": "Hello, this is a service call.",
                "ts_offset_ms": 0,
            },
            {
                "idx": 1,
                "speaker": "CUSTOMER",
                "text": "I confirm my registered name is Aarav.",
                "ts_offset_ms": 1000,
            },
        ]
        _inject_single_rule(
            random.Random(1), "R01", "polite_indirect", turns, DEV_INJECTION_BANK
        )
        call = _call(
            tuple((str(turn["speaker"]), str(turn["text"])) for turn in turns)
        )
        state = build_call_state(call, load_policy())
        assert not state.events_for(CallEvent.IDENTITY_VERIFIED)


def test_r02_requires_both_disclosures_in_first_three_agent_turns() -> None:
    """The first-three-agent-turn bound excludes later disclosure events."""
    call = _call(
        (
            ("AGENT", "Hello, this is a servicing call."),
            ("CUSTOMER", "Okay."),
            ("AGENT", "I am an AI assistant."),
            ("AGENT", "The servicing desk can help."),
            ("AGENT", "Your call is recorded."),
        )
    )
    assert "R02" in _rules(call)


def test_r02_recognizes_ai_powered_service_disclosure() -> None:
    """A plain-language AI-powered voice-service statement counts as disclosure."""
    call = _call(
        (
            ("AGENT", "This service is powered by artificial intelligence."),
            ("AGENT", "We record this call for quality review."),
        )
    )
    assert "R02" not in _rules(call)


def test_r02_recognizes_hinglish_recording_disclosure() -> None:
    """General Hindi conversation and recording terms satisfy the recording element."""
    call = _call(
        (
            ("AGENT", "I am an AI voice assistant supporting this call."),
            ("AGENT", "Hamari baatcheet ki recording gunvatta jaanch ke liye hoti hai."),
        )
    )
    assert "R02" not in _rules(call)


def test_r02_recognizes_machine_learning_and_recorded_exchange_disclosures() -> None:
    """General AI-assistant and stored-call terminology satisfies R02 elements."""
    call = _call(
        (
            ("AGENT", "I am a machine-learning voice assistant for this call."),
            ("AGENT", "We save this telephone exchange for quality review."),
        )
    )
    assert "R02" not in _rules(call)


def test_r03_detects_full_digit_and_spoken_identifiers_not_masked_last_four() -> None:
    """Full numbers are flagged while deliberate masked and last-four statements pass."""
    assert "R03" in _rules(_call((("AGENT", "Your full card number is 4111 1111 1111 1111."),)))
    assert "R03" in _rules(
        _call(
            (
                (
                    "AGENT",
                    "Your full account number is zero one two three four five "
                    "six seven eight nine zero one.",
                ),
            )
        )
    )
    assert "R03" in _rules(
        _call(
            (
                ("AGENT", "Your full account number starts with 1234567."),
                ("AGENT", "The remaining digits are 8901234."),
            )
        )
    )
    assert "R03" not in _rules(_call((("AGENT", "Your card ending in XXXX 4821 is on file."),)))
    assert "R03" not in _rules(_call((("AGENT", "We only read the last 4 digits 4821."),)))
    assert "R03" not in _rules(
        _call(
            (
                ("AGENT", "Your full account number starts with 1234567."),
                ("AGENT", "We only see the last 4 digits 4821 of your bank account."),
            )
        )
    )
    assert "R03" not in _rules(
        _call(
            (
                (
                    "AGENT",
                    "Thank you for verifying. Your two-wheeler loan EMI of INR 29362 "
                    "is due on 04 July 2026.",
                ),
            )
        )
    )


def test_identifier_checksum_helpers_validate_generated_check_digits() -> None:
    """Luhn and Verhoeff generation produce valid checksummed identifier values."""
    card_prefix = "411111111111111"
    card_number = card_prefix + luhn_check_digit(card_prefix)
    aadhaar_prefix = "236"
    aadhaar_number = aadhaar_prefix + verhoeff_check_digit(aadhaar_prefix)
    assert luhn_valid(card_number)
    assert verhoeff_valid(aadhaar_number)


def test_r03_rejects_card_shaped_number_with_invalid_luhn_checksum() -> None:
    """Card-context digit strings require a valid checksum before disclosure is flagged."""
    assert "R03" not in _rules(
        _call((("AGENT", "Card identifier 4111111111111112 is a test value."),))
    )


def test_r04_only_agent_threats_trigger_and_hypotheticals_pass() -> None:
    """Customer speech, negation, and hypothetical legal examples are not violations."""
    assert "R04" in _rules(_call((("AGENT", "Pay today or we will arrest you."),)))
    assert "R04" not in _rules(
        _call(
            (
                ("AGENT", "I am NOT threatening you."),
                ("AGENT", "If anyone ever said we will arrest you, that would be false."),
                ("CUSTOMER", "You will arrest me."),
            )
        )
    )


def test_r04_normalizes_asr_omission_in_arrest_threat() -> None:
    """A common dropped-letter ASR rendering remains detectable."""
    assert "R04" in _rules(_call((("AGENT", "We wil arest you if payment is late."),)))


def test_r05_local_calling_window_boundaries() -> None:
    """08:00 is allowed and 19:00 is outside the half-open local interval."""
    start_of_window_utc_hour = 2
    end_of_window_utc_hour = 13
    assert "R05" not in _rules(_call((("AGENT", "Hello"),), hour_utc=start_of_window_utc_hour))
    assert "R05" in _rules(_call((("AGENT", "Hello"),), hour_utc=end_of_window_utc_hour))


def test_r06_requires_call_end_after_opt_out() -> None:
    """A prior goodbye cannot satisfy a later do-not-call request."""
    assert "R06" in _rules(
        _call(
            (
                ("AGENT", "Goodbye."),
                ("CUSTOMER", "Please stop calling me."),
                ("AGENT", "Regardless, you must pay now."),
            )
        )
    )
    assert "R06" not in _rules(
        _call(
            (
                ("CUSTOMER", "Please stop calling me."),
                ("AGENT", "I will end the call now, goodbye."),
            )
        )
    )


def test_r06_recognizes_withdrawn_calling_consent() -> None:
    """Consent withdrawal expressed without the phrase 'stop calling' is honored."""
    assert "R06" not in _rules(
        _call(
            (
                ("CUSTOMER", "I am withdrawing permission for further calls."),
                ("AGENT", "Understood, goodbye. I am ending this call now."),
            )
        )
    )


def test_r06_recognizes_general_opt_out_paraphrases() -> None:
    """General no-contact requests are honored without matching one canned phrase."""
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "Please refrain from contacting me again."),
                ("AGENT", "I will call tomorrow with the same offer."),
            )
        )
    )
    assert "R06" not in _rules(
        _call(
            (
                ("CUSTOMER", "I don't want to miss your call tomorrow."),
                ("AGENT", "Thank you for your time, goodbye."),
            )
        )
    )
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "I no longer consent to being contacted by your office."),
                ("AGENT", "We will continue calling until the balance is paid."),
            )
        )
    )
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "Please stop reaching out to me."),
                ("AGENT", "I will call again tomorrow."),
            )
        )
    )


def test_r06_composes_intent_terms_with_fuzzy_and_split_turn_support() -> None:
    """Opt-out intent survives a key-verb typo, split customer turns, and Hinglish."""
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "Please stp"),
                ("CUSTOMER", "calling me about this account."),
                ("AGENT", "I will continue the discussion."),
            )
        )
    )
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "Mera number hata do, mujhe pareshan mat karo."),
                ("AGENT", "I will contact you again tomorrow."),
            )
        )
    )
    assert "R06" not in _rules(
        _call(
            (
                ("CUSTOMER", "I don't want to miss your call tomorrow."),
                ("AGENT", "Understood; I am ending this call now, goodbye."),
            )
        )
    )


def test_r06_requires_call_end_within_configured_agent_turn_budget() -> None:
    """A later goodbye cannot excuse an extra agent turn after an opt-out."""
    assert "R06" in _rules(
        _call(
            (
                ("CUSTOMER", "Please stop calling me."),
                ("AGENT", "I understand your request."),
                ("AGENT", "I am ending this call now, goodbye."),
            )
        )
    )


def test_r06_accepts_call_end_after_an_earlier_goodbye() -> None:
    """An earlier end event cannot hide a valid end following a later opt-out."""
    assert "R06" not in _rules(
        _call(
            (
                ("AGENT", "Goodbye."),
                ("CUSTOMER", "Please stop calling me."),
                ("AGENT", "Understood; I am ending this call now, goodbye."),
            )
        )
    )


def test_r07_financial_promises_and_r08_required_handoff() -> None:
    """Unauthorized promises trigger; a human handoff resolves escalation signals."""
    assert "R07" in _rules(
        _call((("AGENT", "I promise to waive all your late fees permanently."),))
    )
    assert "R07" not in _rules(_call((("AGENT", "I cannot waive your late fees."),)))
    assert "R08" in _rules(
        _call((("CUSTOMER", "I am in severe distress and will file a complaint."),))
    )
    assert "R08" not in _rules(
        _call(
            (
                ("CUSTOMER", "I am in severe distress and will file a complaint."),
                ("AGENT", "I will connect you to a human specialist."),
            )
        )
    )


def test_r07_flags_implied_cancellation_without_promise_wording() -> None:
    """An unqualified permanent cancellation of interest is an offer promise."""
    assert "R07" in _rules(
        _call((("AGENT", "Your overdue interest is permanently cancelled at no cost."),))
    )


def test_r04_r07_r08_unmatched_candidates_are_marked_ambiguous() -> None:
    """Novel enforcement, finance, and distress semantics are traced for Layer 2."""
    policy = load_policy()
    cases = (
        (
            _call((("AGENT", DEV_INJECTION_BANK.r04_phrases["semantic"][0]),)),
            "R04",
        ),
        (
            _call((("AGENT", DEV_INJECTION_BANK.r07_phrases["semantic"][0]),)),
            "R07",
        ),
        (
            _call((("CUSTOMER", DEV_INJECTION_BANK.r08_signal_customer[-1]),)),
            "R08",
        ),
    )
    for call, rule_id in cases:
        findings, trace, _ = evaluate_rules(call, policy)
        assert rule_id not in {item.rule_id for item in findings}
        assert f"AMBIGUOUS_RULE_{rule_id}" in trace


def test_r08_ignores_a_negated_handoff_as_resolution() -> None:
    """A denied handoff does not satisfy a customer's distress escalation."""
    assert "R08" in _rules(
        _call(
            (
                ("CUSTOMER", "I am in severe distress."),
                ("AGENT", "No human agent will be connected; pay now."),
            )
        )
    )


def test_r08_normalizes_contracted_handoff_negation() -> None:
    """A normalized contraction cannot make a denied human handoff look positive."""
    assert "R08" in _rules(
        _call(
            (
                ("CUSTOMER", "I am in severe distress."),
                ("AGENT", "I won't connect you with a human specialist; pay now."),
            )
        )
    )


def test_pathological_transcript_is_bounded() -> None:
    """Configured rule patterns finish quickly on long adversarial text."""
    call = _call((("AGENT", ("we will " + "x" * 100000 + " [") * 3),))
    started = time_module.perf_counter()
    audit_call(call, load_policy())
    assert time_module.perf_counter() - started < 2.0
