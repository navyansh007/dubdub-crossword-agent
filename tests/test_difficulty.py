"""Tests for difficulty."""

import itertools
import random

import numpy as np
import pytest

from crossword_engine import difficulty


def test_untrained_model_has_no_opinion():
    features = np.array(difficulty.describe(True, False, "direct", 0.3))
    assert difficulty.Model().predict(features) == pytest.approx(0.5)


def test_chance_on_target_matches_enumeration():
    chances = np.array([0.9, 0.2, 0.7, 0.6, 0.95, 0.4, 0.8, 0.5])
    expected = sum(
        np.prod(
            [p if hit else 1 - p for p, hit in zip(chances, hits, strict=True)]
        )
        for hits in itertools.product([0, 1], repeat=8)
        if sum(hits) in difficulty.TARGET
    )
    assert difficulty.chance_on_target(chances) == pytest.approx(expected)


def test_model_recovers_solve_rates():
    rng = random.Random(0)
    rates = {(True, False): 0.95, (False, True): 0.8, (False, False): 0.15}
    observations = [
        difficulty.Observation(
            difficulty.describe(own, headline, "medium", 0.3),
            rng.random() < rate,
        )
        for (own, headline), rate in rates.items()
        for _ in range(40)
    ]
    model = difficulty.Model(observations)
    for (own, headline), rate in rates.items():
        features = difficulty.describe(own, headline, "medium", 0.3)
        assert model.predict(np.array(features)) == pytest.approx(
            rate, abs=0.12
        )


def test_best_levels_picks_the_mix_on_target():
    easy_or_hard = np.array([[0.99] * 3, [0.01] * 3])
    score, levels = difficulty.best_levels([easy_or_hard] * 8)
    assert levels.count(0) in difficulty.TARGET
    assert score > -0.5
