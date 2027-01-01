"""Tests that the supplied checker works in this setup."""

import json
import pathlib

_STARTER = pathlib.Path(__file__).parents[1] / "starter"


def test_sample_puzzle_passes(check):
    sample = (_STARTER / "sample_puzzle.json").read_text()
    assert not check(json.loads(sample))
