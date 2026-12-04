"""Property tests for deterministic synthetic call generation.

Invariant: Equal seeds produce equal structured calls for every supported
dev/held-out selector, independent of global random state.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from src.generator.injector import stream_calls
from src.generator.templates import DatasetSplit


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    count=st.integers(min_value=1, max_value=8),
    split=st.sampled_from(tuple(DatasetSplit)),
)
def test_call_streams_are_seed_deterministic(seed: int, count: int, split: DatasetSplit) -> None:
    """Same seed/split reproduces byte-equivalent generated record structures."""
    assert list(stream_calls(count, seed, split)) == list(stream_calls(count, seed, split))
