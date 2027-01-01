"""Builds connected 9x9 crossword layouts from a pool of words."""

from collections.abc import Iterator
import dataclasses
import random

SIZE = 9
WORD_COUNT = 8
_BRANCHES = 6
_NODES_PER_TRY = 25

Cell = tuple[int, int]


@dataclasses.dataclass(frozen=True)
class Placement:
    """A word on the grid, with zero-based coordinates."""

    answer: str
    row: int
    col: int
    down: bool

    def cells(self) -> list[Cell]:
        """Returns the cells the word covers, in reading order."""
        dr, dc = (1, 0) if self.down else (0, 1)
        return [
            (self.row + i * dr, self.col + i * dc)
            for i in range(len(self.answer))
        ]


def _letters(layout: list[Placement]) -> dict[Cell, str]:
    return {
        cell: letter
        for word in layout
        for cell, letter in zip(word.cells(), word.answer, strict=True)
    }


def _count_crossings(letters: dict[Cell, str], word: Placement) -> int:
    """Returns how many cells the word shares, or 0 if it cannot be placed."""
    cells = word.cells()
    if min(cells[0]) < 0 or max(cells[-1]) >= SIZE:
        return 0
    dr, dc = (1, 0) if word.down else (0, 1)
    before = (word.row - dr, word.col - dc)
    after = (cells[-1][0] + dr, cells[-1][1] + dc)
    if before in letters or after in letters:
        return 0
    crossings = 0
    previous_shared = False
    for (row, col), letter in zip(cells, word.answer, strict=True):
        shared = (row, col) in letters
        if shared:
            if previous_shared or letters[row, col] != letter:
                return 0
            crossings += 1
        elif (row + dc, col + dr) in letters or (row - dc, col - dr) in letters:
            return 0
        previous_shared = shared
    return crossings


def _moves(
    layout: list[Placement], pool: list[str], rng: random.Random
) -> list[Placement]:
    """Returns the most promising next placements, best first."""
    letters = _letters(layout)
    used = {word.answer for word in layout}
    scored = []
    for answer in pool:
        if answer in used:
            continue
        for (row, col), letter in letters.items():
            for i, char in enumerate(answer):
                if char != letter:
                    continue
                for word in (
                    Placement(answer, row - i, col, True),
                    Placement(answer, row, col - i, False),
                ):
                    if crossings := _count_crossings(letters, word):
                        scored.append((crossings + rng.random(), word))
    scored.sort(key=lambda item: -item[0])
    return [word for _, word in scored[:_BRANCHES]]


def _search(
    start: Placement, pool: list[str], rng: random.Random
) -> list[Placement] | None:
    """Runs a depth-first search from one word, within a node budget."""
    stack = [[start]]
    for _ in range(_NODES_PER_TRY):
        if not stack:
            return None
        layout = stack.pop()
        if len(layout) == WORD_COUNT:
            return layout
        moves = _moves(layout, pool, rng)
        stack.extend([*layout, word] for word in reversed(moves))
    return None


def generate_layouts(
    words: list[str], rng: random.Random, tries: int = 200
) -> Iterator[list[Placement]]:
    """Yields valid layouts found from random starting words.

    Args:
        words: Candidate answers in capital letters.
        rng: Source of randomness, seeded by the caller.
        tries: Number of random starts.

    Yields:
        Layouts of exactly WORD_COUNT connected words.
    """
    pool = sorted({word for word in words if 3 <= len(word) <= SIZE})
    if len(pool) < WORD_COUNT:
        return
    for _ in range(tries):
        answer = rng.choice(pool)
        line = rng.randrange(SIZE)
        offset = rng.randrange(SIZE - len(answer) + 1)
        down = rng.random() < 0.5
        row, col = (offset, line) if down else (line, offset)
        layout = _search(Placement(answer, row, col, down), pool, rng)
        if layout:
            yield layout


def render(layout: list[Placement]) -> list[str]:
    """Returns the grid as rows of letters, with # for empty cells."""
    letters = _letters(layout)
    return [
        "".join(letters.get((row, col), "#") for col in range(SIZE))
        for row in range(SIZE)
    ]


def number(layout: list[Placement]) -> dict[str, Placement]:
    """Returns the words keyed by standard crossword id, such as 1D."""
    starts = sorted({(word.row, word.col) for word in layout})
    return {
        f"{starts.index((word.row, word.col)) + 1}{'AD'[word.down]}": word
        for word in sorted(layout, key=lambda w: (w.row, w.col, w.down))
    }
