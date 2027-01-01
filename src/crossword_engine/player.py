"""Plays a puzzle under one persona's rules, without seeing any answers."""

from collections.abc import Callable
import dataclasses

MISS_LIMITS = {
    "sports_fan": 3,
    "entertainment_fan": 4,
    "current_affairs_fan": 6,
}
_MAX_LOOKS = 3

Cell = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Clue:
    """A clue and the cells its answer fills."""

    id: str
    text: str
    cells: tuple[Cell, ...]


@dataclasses.dataclass(frozen=True)
class OpenClue:
    """An unsolved clue as the player sees it.

    Attributes:
        id: Crossword id, such as 1D.
        text: The clue.
        pattern: Known letters, with _ for unknown ones.
        wrong: Guesses already marked wrong.
    """

    id: str
    text: str
    pattern: str
    wrong: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Guess:
    """A guess and how sure the player is, from 0 to 1."""

    id: str
    text: str
    confidence: float


def _fits(guess: str, pattern: str) -> bool:
    return len(guess) == len(pattern) and all(
        known in ("_", letter)
        for letter, known in zip(guess, pattern, strict=True)
    )


class _Game:
    """Tracks the state of one play."""

    def __init__(self, clues: list[Clue], miss_limit: int):
        self.letters: dict[Cell, str] = {}
        self.attempts: list[dict] = []
        self.solved: set[str] = set()
        self._clues = clues
        self._wrong: dict[str, list[str]] = {clue.id: [] for clue in clues}
        self._miss_limit = miss_limit
        self._streak = 0

    @property
    def gave_up(self) -> bool:
        return self._streak >= self._miss_limit

    @property
    def over(self) -> bool:
        return self.gave_up or len(self.solved) == len(self._clues)

    def open_clues(self) -> dict[str, OpenClue]:
        return {
            clue.id: OpenClue(
                clue.id,
                clue.text,
                "".join(self.letters.get(cell, "_") for cell in clue.cells),
                tuple(self._wrong[clue.id]),
            )
            for clue in self._clues
            if clue.id not in self.solved
        }

    def record(self, clue_id: str, guess: str, correct: bool) -> None:
        self.attempts.append({"word": clue_id, "guess": guess})
        if not correct:
            self._streak += 1
            self._wrong[clue_id].append(guess)
            return
        self._streak = 0
        self.solved.add(clue_id)
        cells = next(c.cells for c in self._clues if c.id == clue_id)
        self.letters.update(zip(cells, guess, strict=True))


def play(
    persona: str,
    clues: list[Clue],
    ask: Callable[[list[OpenClue]], list[Guess]],
    check: Callable[[str, str], bool],
) -> dict:
    """Plays one puzzle and returns the log in the submission format.

    The player enters its most confident guesses first. After a miss it looks
    at the grid again if new letters have appeared. Clues it never guessed are
    recorded as blank misses at the end.

    Args:
        persona: A key of MISS_LIMITS.
        clues: The puzzle's clues.
        ask: Returns guesses for the open clues.
        check: Returns whether a guess for a clue id is correct.
    """
    game = _Game(clues, MISS_LIMITS[persona])
    for _ in range(_MAX_LOOKS):
        letters_seen = len(game.letters)
        guesses = ask(list(game.open_clues().values()))
        for guess in sorted(guesses, key=lambda g: -g.confidence):
            clue = game.open_clues().get(guess.id)
            text = "".join(c for c in guess.text.upper() if "A" <= c <= "Z")
            if not clue or text in clue.wrong or not _fits(text, clue.pattern):
                continue
            correct = check(guess.id, text)
            game.record(guess.id, text, correct)
            new_letters = len(game.letters) > letters_seen
            if game.over or (not correct and new_letters):
                break
        if game.over or len(game.letters) == letters_seen:
            break
    for clue in game.open_clues().values():
        if not game.gave_up and not clue.wrong:
            game.record(clue.id, "", False)
    return {
        "persona": persona,
        "attempts": game.attempts,
        "gave_up": game.gave_up,
        "words_solved": len(game.solved),
    }
