"""Collects the real run shown in the demo. Needs no API key.

Usage: uv run python docs/demo/export.py
"""

import json
import math
import pathlib
from unittest import mock

from crossword_engine import creator
from crossword_engine import difficulty
from crossword_engine import engine
from crossword_engine import grid
from crossword_engine import llm
from crossword_engine import news
from crossword_engine import reader

_ROOT = pathlib.Path(__file__).parents[2]
_RUNS = _ROOT / "runs"
_DATE = engine.FINAL_DATES[0]


def _load(path: str):
    return json.loads((_RUNS / path).read_text())


def _offline(_: dict):
    raise RuntimeError("the demo uses saved replies only")


def _replay_search() -> tuple[list[dict], dict, list[int]]:
    """Runs the creator's search again and records every layout it scored."""
    client = llm.Client(_RUNS, _offline)
    state = creator.State(**_load("train/state_5.json"))
    articles = news.fetch_day(_DATE, _ROOT / "data" / "news")
    tested = 0
    for topic in news.TOPIC_SECTIONS:
        own = [article for article in articles if article.topic == topic]
        written = creator._write(client, "final", own, state)
        tested += sum(len(candidate.clues) for candidate in written)
    candidates = creator.find_candidates(client, "final", articles, state)
    kept = sum(len(candidate.clues) for candidate in candidates)
    layouts, scores = [], []
    find, score = creator._layouts, difficulty.best_levels

    def record_layouts(*args):
        for layout in find(*args):
            layouts.append(grid.render(layout))
            yield layout

    def record_scores(chances):
        result = score(chances)
        scores.append(result[0])
        return result

    with (
        mock.patch.object(creator, "_layouts", record_layouts),
        mock.patch.object(difficulty, "best_levels", record_scores),
    ):
        draft = creator.assemble(candidates, state, "final-1", _DATE)
    search = [
        {"grid": rows, "chance": round(math.exp(value), 4)}
        for rows, value in zip(layouts, scores, strict=True)
    ]
    return search, draft.puzzle, [tested, kept]


def main() -> None:
    """Writes data.js next to the demo page."""
    search, rebuilt, clues = _replay_search()
    puzzle = _load("final/final-1.json")
    if rebuilt["grid"] != puzzle["grid"]:
        raise RuntimeError("the replay does not match the saved puzzle")
    notes = _load("final/final-1_notes.json")
    log = _load("train/improvement_log.json")
    data = {
        "date": _DATE,
        "stories": [
            {"topic": article.topic, "title": article.title}
            for article in news.fetch_day(_DATE, _ROOT / "data" / "news")
        ],
        "clues": clues,
        "search": search,
        "puzzle": puzzle,
        "checks": {key: note["headline_check"] for key, note in notes.items()},
        "topics": reader.TOPICS,
        "rounds": [
            {
                "solved": list(entry["words_solved"].values()),
                "chances": list(
                    entry["what_changed"]["solve_chances_after"].values()
                ),
            }
            for entry in log
        ],
        "comparison": _load("final/comparison.json"),
        "target": difficulty.TARGET,
    }
    target = pathlib.Path(__file__).with_name("data.js")
    body = json.dumps(data, ensure_ascii=False, indent=1)
    target.write_text(f"const DATA = {body};\n")


if __name__ == "__main__":
    main()
