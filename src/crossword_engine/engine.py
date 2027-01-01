"""Runs the learning rounds and the final puzzles."""

from concurrent import futures
import dataclasses
import datetime
import json
import pathlib
import zoneinfo

from crossword_engine import creator
from crossword_engine import difficulty
from crossword_engine import grid
from crossword_engine import llm
from crossword_engine import news
from crossword_engine import player
from crossword_engine import reader

PILOT_DATE = "2026-12-24"
TRAINING_DATES = (
    "2026-12-25",
    "2026-12-26",
    "2026-12-27",
    "2026-12-28",
    "2026-12-29",
)
FINAL_DATES = ("2026-12-30", "2026-12-31", "2027-01-01")
SPENDING_LIMITS_USD = {"pilot": 0.20, "train": 0.58, "final": 0.90}
_FINAL_PLAYS = 3
_INDIA = zoneinfo.ZoneInfo("Asia/Kolkata")


def _save(path: pathlib.Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _solved(plays: list[dict]) -> dict[str, int]:
    return {play["persona"]: play["words_solved"] for play in plays}


def _on_target(solved: dict[str, int]) -> int:
    return sum(count in difficulty.TARGET for count in solved.values())


def _is_over(date: str) -> bool:
    return date < datetime.datetime.now(_INDIA).date().isoformat()


class Engine:
    """Connects the news, the creator and the player."""

    def __init__(self, root: pathlib.Path, stage: str, send=None):
        """Initializes the engine.

        Args:
            root: Project folder, holding data/ and runs/.
            stage: A key of SPENDING_LIMITS_USD.
            send: Replaces the real Groq call in tests.
        """
        options = {"send": send} if send else {}
        self._news = root / "data" / "news"
        self._runs = root / "runs"
        self._stage = stage
        self._client = llm.Client(
            self._runs, limit_usd=SPENDING_LIMITS_USD[stage], **options
        )

    def _create(
        self, puzzle_id: str, date: str, state: creator.State
    ) -> creator.Draft:
        articles = news.fetch_day(date, self._news)
        candidates = creator.find_candidates(
            self._client, self._stage, articles, state
        )
        return creator.assemble(candidates, state, puzzle_id, date)

    def _play(self, draft: creator.Draft, replay: int = 0) -> list[dict]:
        """Has every persona play the puzzle, and returns their logs."""
        puzzle = draft.puzzle
        articles = news.fetch_day(puzzle["news_date"], self._news)
        answers = {word["id"]: word["answer"] for word in puzzle["words"]}
        clues = [
            player.Clue(
                word["id"],
                word["clue"],
                tuple(
                    grid.Placement(
                        word["answer"],
                        word["row"] - 1,
                        word["col"] - 1,
                        word["direction"] == "down",
                    ).cells()
                ),
            )
            for word in puzzle["words"]
        ]

        def run(persona: str) -> dict:
            ask = reader.asker(
                self._client, self._stage, persona, articles, replay
            )
            return player.play(
                persona, clues, ask, lambda key, text: answers[key] == text
            )

        with futures.ThreadPoolExecutor() as pool:
            return list(pool.map(run, player.MISS_LIMITS))

    def pilot(self) -> dict[str, int]:
        """Plays one puzzle outside the experiment to check the player."""
        draft = self._create("pilot", PILOT_DATE, creator.State())
        plays = self._play(draft)
        folder = self._runs / "pilot"
        _save(folder / "puzzle.json", {**draft.puzzle, "plays": plays})
        _save(folder / "notes.json", draft.notes)
        return _solved(plays)

    def train(self) -> list[dict]:
        """Runs every round, updating the creator after each one.

        Returns:
            The improvement log, with one entry per round.
        """
        folder = self._runs / "train"
        state = creator.State()
        _save(folder / "state_0.json", dataclasses.asdict(state))
        log = []
        for number, date in enumerate(TRAINING_DATES, start=1):
            draft = self._create(f"round-{number}", date, state)
            plays = self._play(draft)
            state, changes = creator.learn(
                self._client, self._stage, draft, plays, state
            )
            solved = _solved(plays)
            log.append(
                {
                    "round": number,
                    "news_date": date,
                    "words_solved": solved,
                    "personas_on_target": _on_target(solved),
                    "player": reader.fingerprint(),
                    "what_changed": changes,
                }
            )
            _save(
                folder / f"round_{number}.json",
                {**draft.puzzle, "plays": plays},
            )
            _save(folder / f"round_{number}_notes.json", draft.notes)
            _save(folder / f"state_{number}.json", dataclasses.asdict(state))
            _save(folder / "improvement_log.json", log)
        return log

    def final(self) -> list[dict]:
        """Makes the submission puzzles and tests whether learning helped.

        The trained creator and an untrained one each make a puzzle for every
        final date. The submitted plays are always the first ones. Dates that
        are not over yet in India are skipped.

        Returns:
            One row per creator and date, with the words solved in each play.
            Repeat plays stop early if the spending limit is reached.
        """
        saved = self._runs / "train" / f"state_{len(TRAINING_DATES)}.json"
        trained = creator.State(**json.loads(saved.read_text()))
        folder = self._runs / "final"
        rows = []
        jobs = []
        for name, state in (
            ("trained", trained),
            ("untrained", creator.State()),
        ):
            for number, date in enumerate(FINAL_DATES, start=1):
                if not _is_over(date):
                    continue
                draft = self._create(f"final-{number}", date, state)
                plays = self._play(draft)
                target = folder if name == "trained" else folder / name
                _save(
                    target / f"final-{number}.json",
                    {**draft.puzzle, "plays": plays},
                )
                _save(target / f"final-{number}_notes.json", draft.notes)
                row = {
                    "creator": name,
                    "news_date": date,
                    "player": reader.fingerprint(),
                    "words_solved": [_solved(plays)],
                }
                rows.append(row)
                jobs.append((draft, row))
        _save(folder / "comparison.json", rows)
        try:
            for draft, row in jobs:
                for replay in range(1, _FINAL_PLAYS):
                    plays = self._play(draft, replay)
                    row["words_solved"].append(_solved(plays))
                    _save(folder / "comparison.json", rows)
        except llm.BudgetExceededError as error:
            print(f"Stopped repeat plays early: {error}")
        return rows

    def spent_usd(self) -> float:
        """Returns everything spent on Groq so far."""
        return self._client.spent_usd()
