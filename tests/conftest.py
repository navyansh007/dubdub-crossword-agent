"""Shared fixtures."""

import importlib.util
import pathlib

import pytest

_CHECKER = pathlib.Path(__file__).parents[1] / "starter" / "check_puzzle.py"

_NEWS_WORDS = """
BUMRAH KOHLI WICKET ASHES STUMPS SPINNER CENTURY CAPTAIN ARSENAL STRIKER
PENALTY MEDAL TENNIS OPENER INNINGS AUCTION COACH TRAILER SEQUEL ALBUM SINGER
ACTOR BIOPIC OSCAR NETFLIX CONCERT DIRECTOR THRILLER REMAKE DEBUT AWARD TEASER
BUDGET MERGER TARIFF RUPEE INFLATION ELECTION CABINET SENATE TREATY LAYOFFS
STARTUP NIFTY BONDS SUMMIT VERDICT MINISTER OUTAGE ROCKET PRIVACY DRONES
CEASEFIRE EMBASSY STRIKE PROTEST REFORM BALLOT CARGO PIPELINE
"""


@pytest.fixture
def news_words():
    """Returns realistic answers for building test grids."""
    return _NEWS_WORDS.split()


@pytest.fixture(scope="session")
def check():
    """Returns the checker supplied with the assignment."""
    spec = importlib.util.spec_from_file_location("check_puzzle", _CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check
