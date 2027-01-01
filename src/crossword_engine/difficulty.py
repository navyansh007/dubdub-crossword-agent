"""Learns how likely each persona is to solve a word, and aims for 5 or 6."""

from collections.abc import Sequence
import dataclasses
import itertools
import math

import numpy as np

TARGET = (5, 6)
LEVELS = {"oblique": -1.0, "medium": 0.0, "direct": 1.0}
FEATURES = ("baseline", "own_topic", "headline", "directness", "crossings")
_PRIOR_VARIANCE = 2.0
_NEWTON_STEPS = 25


@dataclasses.dataclass(frozen=True)
class Observation:
    """One persona's result on one word."""

    features: tuple[float, ...]
    solved: bool


def describe(
    own_topic: bool, in_headline: bool, level: str, crossings: float
) -> tuple[float, ...]:
    """Returns a word's features for one persona, in FEATURES order.

    Args:
        own_topic: Whether the persona read the full story.
        in_headline: Whether the answer appears in any headline that day.
        level: A key of LEVELS.
        crossings: Share of the word's letters that cross other words.
    """
    headline_only = in_headline and not own_topic
    return (
        1.0,
        float(own_topic),
        float(headline_only),
        LEVELS[level],
        crossings,
    )


class Model:
    """Bayesian logistic regression with a prior that favours no outcome."""

    def __init__(self, observations: Sequence[Observation] = ()):
        """Fits the model to everything observed so far."""
        size = len(FEATURES)
        self.weights = np.zeros(size)
        self._covariance = np.eye(size) * _PRIOR_VARIANCE
        if not observations:
            return
        x = np.array([item.features for item in observations])
        y = np.array([item.solved for item in observations], dtype=float)
        for _ in range(_NEWTON_STEPS):
            p = 1 / (1 + np.exp(-x @ self.weights))
            gradient = x.T @ (y - p) - self.weights / _PRIOR_VARIANCE
            curvature = (x.T * (p * (1 - p))) @ x
            precision = curvature + np.eye(size) / _PRIOR_VARIANCE
            self._covariance = np.linalg.inv(precision)
            self.weights = self.weights + self._covariance @ gradient

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Returns solve chances, pulled towards 0.5 where data is thin."""
        mean = features @ self.weights
        variance = np.einsum(
            "...i,ij,...j->...", features, self._covariance, features
        )
        return 1 / (1 + np.exp(-mean / np.sqrt(1 + math.pi * variance / 8)))


def chance_on_target(chances: np.ndarray) -> np.ndarray:
    """Returns the chance that the number of solved words is in TARGET.

    Args:
        chances: Solve chances, with words on the last axis.
    """
    words = chances.shape[-1]
    counts = np.zeros((*chances.shape[:-1], words + 1))
    counts[..., 0] = 1.0
    for i in range(words):
        p = chances[..., i, None]
        solved = np.roll(counts, 1, axis=-1)
        solved[..., 0] = 0.0
        counts = counts * (1 - p) + solved * p
    return counts[..., list(TARGET)].sum(axis=-1)


def best_levels(chances: Sequence[np.ndarray]) -> tuple[float, list[int]]:
    """Picks one clue per word to put every persona on target.

    Args:
        chances: For each word, solve chances shaped (clues, personas).

    Returns:
        The score (sum of log chances on target, at most 0) and the index of
        the chosen clue for each word.
    """
    choices = np.array(
        list(itertools.product(*(range(len(word)) for word in chances)))
    )
    picked = np.stack(
        [word[choices[:, i]] for i, word in enumerate(chances)], axis=-1
    )
    scores = np.log(chance_on_target(picked)).sum(axis=-1)
    best = int(scores.argmax())
    return float(scores[best]), choices[best].tolist()
