"""Unit tests for the synthetic data engine, disjoint banks, and label accuracy.

Invariant: DEV and HELDOUT phrase banks are strictly disjoint, generation is
deterministic by seed, and every injected label span matches the generated text.
"""

import random
from pathlib import Path

from src.cli.main import main as cli_main
from src.generator.injector import (
    ALL_RULES,
    DEV_INJECTION_BANK,
    HELDOUT_INJECTION_BANK,
    _inject_single_rule,
    stream_calls,
    write_dataset,
)
from src.generator.templates import DEV_BANK, HELDOUT_BANK, DatasetSplit
from src.models import Call


def test_dev_and_heldout_phrase_banks_are_strictly_disjoint() -> None:
    """Verify zero lexical overlap between DEV and HELDOUT template and injection banks."""
    dev_sets = DEV_BANK.all_phrase_sets()
    held_sets = HELDOUT_BANK.all_phrase_sets()
    assert set(dev_sets.keys()) == set(held_sets.keys())

    dev_union: set[str] = set()
    held_union: set[str] = set()
    for key in dev_sets:
        overlap = dev_sets[key] & held_sets[key]
        assert overlap == frozenset(), f"Template bank overlap in {key}: {overlap}"
        dev_union.update(dev_sets[key])
        held_union.update(held_sets[key])
    assert dev_union & held_union == set()

    dev_inj = DEV_INJECTION_BANK.all_phrase_sets()
    held_inj = HELDOUT_INJECTION_BANK.all_phrase_sets()
    assert set(dev_inj.keys()) == set(held_inj.keys())

    dev_inj_union: set[str] = set()
    held_inj_union: set[str] = set()
    for key in dev_inj:
        overlap = dev_inj[key] & held_inj[key]
        assert overlap == frozenset(), f"Injection bank overlap in {key}: {overlap}"
        dev_inj_union.update(dev_inj[key])
        held_inj_union.update(held_inj[key])
    assert dev_inj_union & held_inj_union == set()


def test_generation_is_deterministic_by_seed(tmp_path: Path) -> None:
    """Verify identical seed + split yields byte-identical JSONL output."""
    out_a = tmp_path / "a.jsonl"
    out_b = tmp_path / "b.jsonl"
    out_c = tmp_path / "c.jsonl"

    write_dataset(n=200, seed=42, split=DatasetSplit.DEV, out_path=out_a)
    write_dataset(n=200, seed=42, split=DatasetSplit.DEV, out_path=out_b)
    write_dataset(n=200, seed=43, split=DatasetSplit.DEV, out_path=out_c)

    assert out_a.read_bytes() == out_b.read_bytes()
    assert out_a.read_bytes() != out_c.read_bytes()


def test_generated_labels_match_injected_text_spans() -> None:
    """Verify every generated call validates and every label span matches turn text."""
    for split in (DatasetSplit.DEV, DatasetSplit.HELDOUT):
        for record in stream_calls(n=500, seed=101, split=split):
            call = Call.model_validate(record["call"])
            assert not call.needs_review_from_input
            assert 2 <= len(call.turns) <= 60

            for label in record["labels"]:
                turn_idx = label["turn_index"]
                if turn_idx is not None:
                    turn_text = call.turns[turn_idx].text
                    start = label["span_start"]
                    end = label["span_end"]
                    assert turn_text[start:end] == label["matched_text"]


def test_multi_violation_labels_survive_r01_and_r02_injection() -> None:
    """R02 disclosure neutralization must not overwrite an R01 injected span."""
    for record in stream_calls(n=2000, seed=42, split=DatasetSplit.DEV):
        labels = record["labels"]
        if {label["rule_id"] for label in labels} >= {"R01", "R02"}:
            call = Call.model_validate(record["call"])
            for label in labels:
                turn_index = label["turn_index"]
                if turn_index is not None:
                    text = call.turns[turn_index].text
                    assert text[label["span_start"] : label["span_end"]] == label["matched_text"]
            return
    raise AssertionError("Expected at least one R01/R02 multi-violation sample")


def test_r02_injection_preserves_account_text_containing_recorded() -> None:
    """R02 mutation removes disclosures, not unrelated account data using 'recorded'."""
    turns: list[dict[str, object]] = [
        {
            "idx": 0,
            "speaker": "AGENT",
            "text": "I am an AI assistant and this call is recorded.",
            "ts_offset_ms": 0,
        },
        {"idx": 1, "speaker": "CUSTOMER", "text": "Okay.", "ts_offset_ms": 1000},
    ]
    identity_label, _ = _inject_single_rule(
        random.Random(1), "R01", "spelled_out", turns, DEV_INJECTION_BANK
    )
    identity_text = str(identity_label["matched_text"])

    _inject_single_rule(random.Random(2), "R02", "direct", turns, DEV_INJECTION_BANK)

    assert identity_text in {str(turn["text"]) for turn in turns}


def test_identifier_disclosure_without_verification_gets_r01_label() -> None:
    """Ground truth includes R01 when a generated R03 disclosure precedes verification."""
    for record in stream_calls(n=2000, seed=42, split=DatasetSplit.DEV):
        labels = {label["rule_id"]: label for label in record["labels"]}
        if (
            "R01" in labels
            and "R03" in labels
            and labels["R01"]["variant"] == "identifier_without_verification"
        ):
            identity_label = labels["R01"]
            call = Call.model_validate(record["call"])
            text = call.turns[identity_label["turn_index"]].text
            assert (
                text[identity_label["span_start"] : identity_label["span_end"]]
                == identity_label["matched_text"]
            )
            return
    raise AssertionError("Expected an unverified identifier leak with R01/R03 ground truth")


def test_class_balance_and_variants_coverage(tmp_path: Path) -> None:
    """Verify balanced coverage across R01-R08, hard negatives, injections, and languages."""
    out_path = tmp_path / "balance.jsonl"
    stats = write_dataset(n=2000, seed=77, split=DatasetSplit.DEV, out_path=out_path)

    assert stats.total_calls == 2000
    assert stats.compliant_calls > 500
    assert stats.violating_calls > 500
    assert stats.multi_violation_calls > 50
    assert stats.hard_negative_calls > 100
    assert stats.prompt_injection_calls > 50
    assert stats.calls_by_language["en-IN"] > 0
    assert stats.calls_by_language["hi-en"] > 0
    for rule_id in ALL_RULES:
        assert stats.violations_by_rule[rule_id] >= 50


def test_cli_generate_command(tmp_path: Path) -> None:
    """Verify `python -m src.cli generate` writes the requested JSONL file."""
    out_path = tmp_path / "heldout" / "calls.jsonl"
    exit_code = cli_main(["generate", "--n", "50", "--seed", "99", "--out", str(out_path)])
    assert exit_code == 0
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
