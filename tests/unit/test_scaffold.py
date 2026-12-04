"""Scaffold verification tests.

Invariant: Core package structure and versioned policy files are present and valid
before feature implementation begins.
"""

from pathlib import Path

import yaml

import src


def test_package_version_present() -> None:
    """Verify the root package exposes a semantic version string."""
    assert isinstance(src.__version__, str)
    assert len(src.__version__.split(".")) == 3


def test_policy_v1_yaml_is_valid() -> None:
    """Verify the baseline policy YAML file loads and defines rules R01-R08."""
    policy_path = Path(__file__).resolve().parents[2] / "src" / "policy" / "policy_v1.yaml"
    assert policy_path.is_file()
    data = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    assert data["policy_version"] == "1.0.0"
    rule_ids = {rule["rule_id"] for rule in data["rules"]}
    assert rule_ids == {"R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"}
