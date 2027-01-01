"""Runs the whole engine offline, with a scripted model."""

import dataclasses
import json
import random
import re

import pytest

from crossword_engine import creator
from crossword_engine import engine
from crossword_engine import grid
from crossword_engine import llm
from crossword_engine import news
from crossword_engine import reader


class _ScriptedGroq:
    """Answers each kind of request the way the real model is asked to."""

    def __init__(self):
        self.requests = []
        self._answers = {}

    def __call__(self, request):
        self.requests.append(request)
        system, user = (m["content"] for m in request["messages"])
        schema = request["response_format"]["json_schema"]["schema"]
        kind = next(iter(schema["properties"]))
        if kind == "guesses":
            reply = {"guesses": self._guess(system, user)}
        elif kind == "diagnosis":
            reply = self._review(user)
        elif system.startswith("You write"):
            reply = {"answers": self._write(user)}
        else:
            reply = {"answers": self._check(system, user)}
        return json.dumps(reply), 1000, 100

    def _write(self, user):
        rows = []
        for story in user.split("[Story ")[1:]:
            number, text = story.split("] ", 1)
            for word in sorted(set(re.findall(r"\b[A-Z]{3,9}\b", text))):
                clues = {}
                for level in ("oblique", "medium", "direct"):
                    clue = f"Hint {len(self._answers)}"
                    self._answers[clue] = word
                    clues[level] = clue
                rows.append({"story": int(number), "answer": word, **clues})
        return rows

    def _check(self, system, user):
        return [
            {"clue": int(n), "answer": self._answers[clue], "confidence": 0.9}
            for n, clue in re.findall(r"(\d+)\. \(.*?\) (.+)", user)
            if self._answers[clue] in system
        ]

    def _guess(self, system, user):
        return [
            {
                "id": key,
                "guess": self._answers[clue],
                "confidence": 0.9,
            }
            for key, clue in re.findall(r"(\w+) \(.*?\): (Hint \d+)", user)
            if self._answers[clue] in system
        ]

    def _review(self, user):
        first = re.search(r"^(\d+[AD]) ", user, re.MULTILINE)[1]
        return {
            "diagnosis": "Too hard.",
            "new_rules": [
                {"rule": "Name the sport.", "evidence": [first]},
                {"rule": "Unsupported.", "evidence": ["99A"]},
            ],
            "retired_rules": [],
        }


@pytest.fixture
def project(tmp_path, news_words):
    """Returns a project folder with invented news for every date."""
    folder = tmp_path / "data" / "news"
    folder.mkdir(parents=True)
    dates = (engine.PILOT_DATE, *engine.TRAINING_DATES, *engine.FINAL_DATES)
    for date in dates:
        words = random.Random(date).sample(news_words, 48)
        stories = [
            news.Article(
                topic,
                f"Headline about {words.pop()}",
                f"https://example.com/{topic}/{i}",
                date,
                f"The story mentions {words.pop()}.",
            )
            for topic in news.TOPIC_SECTIONS
            for i in range(8)
        ]
        rows = [dataclasses.asdict(story) for story in stories]
        (folder / f"{date}.json").write_text(json.dumps(rows))
    return tmp_path


@pytest.fixture(autouse=True)
def _few_layouts(monkeypatch):
    monkeypatch.setattr(creator, "_LAYOUTS", 4)
    monkeypatch.setattr(engine, "_is_over", lambda date: True)


def test_full_run(project, check):
    groq = _ScriptedGroq()
    log = engine.Engine(project, "train", groq).train()
    assert [entry["round"] for entry in log] == [1, 2, 3, 4, 5]
    assert len({entry["player"] for entry in log}) == 1
    added = log[0]["what_changed"]["rules_added"]
    assert [rule["text"] for rule in added] == ["Name the sport."]
    chances = log[-1]["what_changed"]["solve_chances_after"]
    unread = chances["did not read it, headlines do not help"]
    assert unread < chances["did not read it, headlines give the answer"]
    assert unread < chances["read the full story"]

    calls = len(groq.requests)
    assert engine.Engine(project, "train", groq).train() == log
    assert len(groq.requests) == calls

    rows = engine.Engine(project, "final", groq).final()
    assert len(rows) == 6
    assert all(len(row["words_solved"]) == 3 for row in rows)
    for number in range(1, 4):
        path = project / "runs" / "final" / f"final-{number}.json"
        assert not check(json.loads(path.read_text()))


def test_player_sees_only_its_own_stories(project):
    groq = _ScriptedGroq()
    engine.Engine(project, "pilot", groq).pilot()
    day = project / "data" / "news" / f"{engine.PILOT_DATE}.json"
    stories = json.loads(day.read_text())
    prompts = {
        request["messages"][0]["content"]
        for request in groq.requests
        if request["model"] == llm.PLAYER_MODEL
    }
    assert len(prompts) == len(reader.TOPICS)
    for prompt in prompts:
        read = {s["topic"] for s in stories if s["text"] in prompt}
        assert len(read) == 1
        assert all(story["title"] in prompt for story in stories)


@pytest.mark.parametrize(
    ("answer", "clue", "leaks"),
    [
        ("STRIKE", "Workers who are striking do this", True),
        ("KOHLI", "Virat, the batter", False),
        ("RAMAYANA", "Epic starring Rama", True),
        ("KING", "Film making waves", True),
    ],
)
def test_clue_leaks(answer, clue, leaks):
    assert creator._leaks(answer, clue) == leaks


def test_near_twins_cannot_share_a_grid():
    layout = [
        grid.Placement("MEGHNA", 0, 0, False),
        grid.Placement("MEGHANA", 0, 0, True),
    ]
    assert not creator._is_varied(layout, ["a", "b"])
