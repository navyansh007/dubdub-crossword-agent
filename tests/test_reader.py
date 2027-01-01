"""Tests for reader."""

from crossword_engine import player
from crossword_engine import reader


class _FakeClient:
    def __init__(self, replies):
        self._replies = iter(replies)
        self.replays = []

    def ask(self, replay, **_):
        self.replays.append(replay)
        return {"guesses": next(self._replies)}


def test_reply_without_entries_is_asked_again():
    row = {"id": "1A", "guess": "KING", "confidence": 0.9}
    client = _FakeClient([[], [row]])
    ask = reader.asker(client, "test", "sports_fan", [])
    guesses = ask([player.OpenClue("1A", "Film", "____", ())])
    assert guesses == [player.Guess("1A", "KING", 0.9)]
    assert len(set(client.replays)) == 2


def test_blank_entries_are_accepted():
    row = {"id": "1A", "guess": "", "confidence": 0}
    client = _FakeClient([[row]])
    ask = reader.asker(client, "test", "sports_fan", [])
    assert not ask([player.OpenClue("1A", "Film", "____", ())])
    assert len(client.replays) == 1
