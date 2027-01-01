"""Tests for player."""

import random

import pytest

from crossword_engine import grid
from crossword_engine import player

_CLUES = [
    player.Clue("1A", "Pet", ((0, 0), (0, 1), (0, 2))),
    player.Clue("1D", "Farm animal", ((0, 0), (1, 0), (2, 0))),
]


def _random_play(persona, ids, rng):
    skill = rng.random()

    def ask(open_clues):
        return [
            player.Guess(
                clue.id,
                ids[clue.id].answer
                if rng.random() < skill
                else "Z" * len(clue.pattern),
                rng.random(),
            )
            for clue in open_clues
            if rng.random() < 0.8
        ]

    clues = [
        player.Clue(key, "A clue", tuple(word.cells()))
        for key, word in ids.items()
    ]
    return player.play(
        persona, clues, ask, lambda key, text: ids[key].answer == text
    )


def _puzzle(layout, rng):
    date = "2026-12-30"
    source = {"title": "T", "url": "https://e.com", "published_date": date}
    ids = grid.number(layout)
    return {
        "puzzle_id": "test",
        "news_date": date,
        "grid": grid.render(layout),
        "words": [
            {
                "id": key,
                "direction": "down" if word.down else "across",
                "row": word.row + 1,
                "col": word.col + 1,
                "answer": word.answer,
                "clue": "A clue",
                "topic": "other",
                "source": source,
            }
            for key, word in ids.items()
        ],
        "plays": [_random_play(p, ids, rng) for p in player.MISS_LIMITS],
    }


@pytest.mark.parametrize("seed", range(50))
def test_random_plays_pass_supplied_checker(news_words, check, seed):
    rng = random.Random(seed)
    layout = next(grid.generate_layouts(rng.sample(news_words, 24), rng))
    assert not check(_puzzle(layout, rng))


def test_new_letters_prompt_second_look():
    answers = {"1A": "CAT", "1D": "COW"}
    patterns = []

    def ask(open_clues):
        patterns.append([clue.pattern for clue in open_clues])
        key = "1A" if len(patterns) == 1 else "1D"
        return [player.Guess(key, answers[key].lower(), 0.9)]

    log = player.play(
        "sports_fan", _CLUES, ask, lambda key, text: answers[key] == text
    )
    assert patterns == [["___", "___"], ["C__"]]
    assert log["words_solved"] == 2


def test_blanks_count_towards_giving_up():
    clues = [player.Clue(str(i), "?", ((i, 0),)) for i in range(8)]
    log = player.play("sports_fan", clues, lambda _: [], lambda *_: False)
    assert log["gave_up"]
    assert [a["guess"] for a in log["attempts"]] == [""] * 3
