"""Tests for grid."""

import random

import pytest

from crossword_engine import grid


def test_overlapping_word_is_rejected():
    strike = grid.Placement("STRIKE", 0, 0, False)
    striker = grid.Placement("STRIKER", 0, 0, False)
    letters = dict(zip(strike.cells(), strike.answer, strict=True))
    assert grid._count_crossings(letters, striker) == 0


@pytest.mark.parametrize("seed", range(100))
def test_random_pool_gives_numbered_layout(news_words, seed):
    rng = random.Random(seed)
    layout = next(grid.generate_layouts(rng.sample(news_words, 24), rng), None)
    assert layout
    assert len(grid.number(layout)) == grid.WORD_COUNT


def test_small_pool_gives_nothing():
    words = ["CAT", "COW"]
    assert not list(grid.generate_layouts(words, random.Random(0)))
