"""The creator: writes clues, assembles puzzles and learns from plays."""

from collections.abc import Iterator
from concurrent import futures
import dataclasses
import difflib
import itertools
import random
import re

import numpy as np

from crossword_engine import difficulty
from crossword_engine import grid
from crossword_engine import llm
from crossword_engine import news
from crossword_engine import reader

_ANSWERS_PER_STORY = 3
_MAX_WORDS_PER_STORY = 2
_MAX_SIMILARITY = 0.8
_POOL_SIZE = 24
_LAYOUTS = 150
_SELF_REFERENCE = re.compile(
    r"\b(story|article|critique|mentioned|listed among)\b", re.IGNORECASE
)
_MAX_RULES = 8
_MAX_NEW_RULES = 3
_WRITER_TOKENS = 14000
_SOLVER_TOKENS = 12000
_REVIEWER_TOKENS = 8000

_WRITER = """You write a small daily news crossword that people enjoy.

For every story choose {count} different answers, so {total} answers in all. An
answer is one word of 3 to 9 letters, A to Z only, that appears in that story
exactly as you spell it. Prefer well-known names, places, teams, titles and
vivid things. Avoid dull general words, obscure initials and little-known
surnames. Where the headline has a good answer, take one from the headline.
Take the others from the body of the story, using words that are not in the
headline.

Write three different clues for every answer. None may be empty.
- oblique: a playful hint. A reader of the story gets it after some thought.
- medium: states a fact from the story plainly.
- direct: the easiest fair clue, such as a definition plus the key fact.

Rules for every clue:
- At most 15 words, and true according to the story.
- Exactly one sensible answer of that length.
- Makes sense to someone who has not seen the story. Name the person, team,
  film, company or place involved. Never write "the case", "the game", "she"
  or "the company" without saying which.
- Never mentions a story, article, review or report.
- Never contains the answer, part of it, or another form of it.
- No jokes about death, crime, illness or suffering.

Bad: "Initials of the body discussed." Good: "City where India sealed the
series against Sri Lanka with a day to spare."
{rules}"""
_CHECKER = """You check crossword clues against news stories. For each numbered
clue, give the one-word answer that fits best, in capital letters, with exactly
the stated number of letters, and your confidence from 0 to 1. Use the stories
below. Give an empty answer if the clue:
- is unfair, or is not supported by the stories;
- has several equally good answers;
- is too vague to make sense without the stories, for example "the game" or
  "she" without saying which game or who.

{stories}"""
_HEADLINE_SOLVER = """You have seen only today's news headlines, listed below.
For each numbered crossword clue, give the one-word answer in capital letters,
with exactly the stated number of letters, and your confidence from 0 to 1. Use
the headlines and ordinary general knowledge. Give an empty answer if you
cannot tell.

{headlines}"""
_REVIEWER = """You improve the clue writing of a daily news crossword. Three
fixed readers play each puzzle. Each read the full stories on its own topic and
only the headlines of the rest. The goal is for every reader to solve exactly 5
or 6 of the 8 words, so each reader should miss 2 or 3. Misses by readers who
did not read the story are expected and are not a fault.

A separate model already decides how hard each word should be and which words
to mix. Do not propose rules that make clues easier or harder in general, or
that tie clues to headlines. Your job is fairness and fun. Look for:
- a reader who read the story but still missed the word;
- wrong guesses that fit the clue as well as the answer does;
- clues that are dull, clumsy or confusing.

Propose at most {limit} new rules for writing clues or choosing answers. Each
must be general, one sentence, follow from the results, differ from the current
rules, and cite the word ids that show the problem. Propose none if the results
do not support one. Retire a current rule if the results show it does not help.
Say in the diagnosis, in two or three plain sentences, what happened and why,
including whether the puzzle was too easy or too hard and for whom."""


def _object(**properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


_TEXT = {"type": "string"}
_WRITER_SCHEMA = _object(
    answers=_array(
        _object(
            story={"type": "integer"},
            answer=_TEXT,
            oblique=_TEXT,
            medium=_TEXT,
            direct=_TEXT,
        )
    )
)
_SOLVER_SCHEMA = _object(
    answers=_array(
        _object(
            clue={"type": "integer"},
            answer=_TEXT,
            confidence={"type": "number"},
        )
    )
)
_REVIEWER_SCHEMA = _object(
    diagnosis=_TEXT,
    new_rules=_array(_object(rule=_TEXT, evidence=_array(_TEXT))),
    retired_rules=_array(_object(rule_id=_TEXT, reason=_TEXT)),
)


@dataclasses.dataclass(frozen=True)
class Clue:
    """A clue, and how surely the headlines alone give away its answer."""

    text: str
    headline_check: float = 0.0


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A possible answer, with one clue for each difficulty level."""

    answer: str
    article: news.Article
    clues: dict[str, Clue]


@dataclasses.dataclass
class State:
    """Everything the creator has learned. Saved after each round."""

    round: int = 0
    rules: list[dict] = dataclasses.field(default_factory=list)
    observations: list[dict] = dataclasses.field(default_factory=list)

    def model(self) -> difficulty.Model:
        """Returns the difficulty model fitted to all observations."""
        return difficulty.Model(
            [
                difficulty.Observation(tuple(o["features"]), o["solved"])
                for o in self.observations
            ]
        )


@dataclasses.dataclass(frozen=True)
class Draft:
    """A finished puzzle that has not been played.

    Attributes:
        puzzle: The puzzle in the submission format, with no plays.
        notes: For each word id, the clue level, the headline check, and each
            persona's features and predicted solve chance.
    """

    puzzle: dict
    notes: dict[str, dict]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Z]+", text.upper().replace("'S", "")))


def _leaks(answer: str, clue: str) -> bool:
    """Returns whether the clue gives away the answer."""
    squashed = re.sub(r"[^A-Z]", "", clue.upper())
    stem = answer[:5]
    return answer in squashed or any(
        word.startswith(stem) or (len(word) > 3 and answer.startswith(word))
        for word in _tokens(clue)
    )


def _is_usable(answer: str, clue: str) -> bool:
    return bool(
        clue.strip()
        and not _SELF_REFERENCE.search(clue)
        and not _leaks(answer, clue)
    )


def _numbered(articles: list[news.Article]) -> str:
    return "\n\n".join(
        f"[Story {i}] {a.title}\n{a.text}" for i, a in enumerate(articles)
    )


def _write(
    client: llm.Client, stage: str, articles: list[news.Article], state: State
) -> list[Candidate]:
    """Asks for answers and clues, keeping only those that pass the rules."""
    rules = "".join(f"- {rule['text']}\n" for rule in state.rules)
    answer = client.ask(
        stage=stage,
        model=llm.CREATOR_MODEL,
        system=_WRITER.format(
            count=_ANSWERS_PER_STORY,
            total=_ANSWERS_PER_STORY * len(articles),
            rules=rules,
        ),
        user=_numbered(articles),
        schema=_WRITER_SCHEMA,
        max_tokens=_WRITER_TOKENS,
        effort="medium",
    )
    candidates = []
    for row in answer["answers"]:
        word = row["answer"].strip().upper()
        if not re.fullmatch(rf"[A-Z]{{3,{grid.SIZE}}}", word):
            continue
        if not 0 <= row["story"] < len(articles):
            continue
        article = articles[row["story"]]
        if word not in _tokens(f"{article.title} {article.text}"):
            continue
        clues = {
            level: Clue(row[level].strip())
            for level in difficulty.LEVELS
            if _is_usable(word, row[level])
        }
        candidates.append(Candidate(word, article, clues))
    return candidates


def _solve(
    client: llm.Client,
    stage: str,
    system: str,
    candidates: list[Candidate],
    effort: str,
) -> dict[tuple[str, str], float]:
    """Tries every clue without being shown the answers.

    Returns:
        The confidence of each correct solution, by answer and clue level.
    """
    clues = [
        (candidate.answer, level, clue.text)
        for candidate in candidates
        for level, clue in candidate.clues.items()
    ]
    random.Random(0).shuffle(clues)
    lines = [
        f"{i}. ({len(answer)} letters) {text}"
        for i, (answer, _, text) in enumerate(clues)
    ]
    reply = client.ask(
        stage=stage,
        model=llm.CREATOR_MODEL,
        system=system,
        user="\n".join(lines),
        schema=_SOLVER_SCHEMA,
        max_tokens=_SOLVER_TOKENS,
        effort=effort,
    )
    solutions = {row["clue"]: row for row in reply["answers"]}
    return {
        (answer, level): min(max(solutions[i]["confidence"], 0.0), 1.0)
        for i, (answer, level, _) in enumerate(clues)
        if i in solutions and solutions[i]["answer"].strip().upper() == answer
    }


def find_candidates(
    client: llm.Client, stage: str, articles: list[news.Article], state: State
) -> list[Candidate]:
    """Returns checked candidates from all topics, without repeated answers.

    Clues that cannot be solved from the full stories are dropped. The rest
    are tried again from the headlines alone, to judge who could solve them.
    """
    headlines = "\n".join(f"- {article.title}" for article in articles)

    def work(topic: str) -> list[Candidate]:
        own = [article for article in articles if article.topic == topic]
        written = _write(client, stage, own, state)
        checker = _CHECKER.format(stories=_numbered(own))
        fair = _solve(client, stage, checker, written, "low")
        fair_only = [
            dataclasses.replace(
                candidate,
                clues={
                    level: clue
                    for level, clue in candidate.clues.items()
                    if (candidate.answer, level) in fair
                },
            )
            for candidate in written
        ]
        solver = _HEADLINE_SOLVER.format(headlines=headlines)
        easy = _solve(client, stage, solver, fair_only, "medium")
        return [
            dataclasses.replace(
                candidate,
                clues={
                    level: Clue(
                        clue.text, easy.get((candidate.answer, level), 0.0)
                    )
                    for level, clue in candidate.clues.items()
                },
            )
            for candidate in fair_only
            if candidate.clues
        ]

    with futures.ThreadPoolExecutor() as pool:
        groups = list(pool.map(work, news.TOPIC_SECTIONS))
    unique = {c.answer: c for group in reversed(groups) for c in group}
    return list(unique.values())


def _features(candidate: Candidate, level: str) -> list[tuple[float, ...]]:
    """Returns the clue's features for each persona."""
    return [
        difficulty.describe(
            candidate.article.topic == topic,
            candidate.clues[level].headline_check,
            level,
        )
        for topic in reader.TOPICS.values()
    ]


def _is_varied(layout: list[grid.Placement], urls: list[str]) -> bool:
    """Returns whether no story dominates and no two answers look alike."""
    answers = [word.answer for word in layout]
    return max(map(urls.count, urls)) <= _MAX_WORDS_PER_STORY and not any(
        difflib.SequenceMatcher(None, first, second).ratio() > _MAX_SIMILARITY
        for first, second in itertools.combinations(answers, 2)
    )


def _layouts(
    candidates: dict[str, Candidate], rng: random.Random
) -> Iterator[list[grid.Placement]]:
    """Yields varied layouts from random parts of the candidate pool."""
    answers = sorted(candidates)
    for _ in range(_LAYOUTS):
        pool = rng.sample(answers, min(_POOL_SIZE, len(answers)))
        for layout in grid.generate_layouts(pool, rng, tries=40):
            urls = [candidates[word.answer].article.url for word in layout]
            if _is_varied(layout, urls):
                yield layout
                break


def assemble(
    candidates: list[Candidate],
    state: State,
    puzzle_id: str,
    date: str,
) -> Draft:
    """Chooses 8 words and clue levels most likely to put all on target.

    Args:
        candidates: Checked candidates for the day.
        state: What the creator has learned so far.
        puzzle_id: Id for the submission file.
        date: ISO date of the news.

    Raises:
        ValueError: If no grid can be built from the candidates.
    """
    rng = random.Random(date)
    by_answer = {candidate.answer: candidate for candidate in candidates}
    model = state.model()
    best = None
    for layout in _layouts(by_answer, rng):
        options = []
        for word in layout:
            candidate = by_answer[word.answer]
            levels = rng.sample(sorted(candidate.clues), len(candidate.clues))
            features = [_features(candidate, level) for level in levels]
            options.append((levels, features))
        score, picks = difficulty.best_levels(
            [model.predict(np.array(features)) for _, features in options]
        )
        if best is None or score > best[0] + 1e-9:
            chosen = {
                word.answer: (levels[pick], features[pick])
                for word, (levels, features), pick in zip(
                    layout, options, picks, strict=True
                )
            }
            best = (score, layout, chosen)
        if not state.observations:
            break
    if best is None:
        raise ValueError(f"no grid found for {date}")
    _, layout, chosen = best
    words, notes = [], {}
    for word_id, word in grid.number(layout).items():
        candidate = by_answer[word.answer]
        level, features = chosen[word.answer]
        words.append(
            {
                "id": word_id,
                "direction": "down" if word.down else "across",
                "row": word.row + 1,
                "col": word.col + 1,
                "answer": word.answer,
                "clue": candidate.clues[level].text,
                "topic": candidate.article.topic,
                "source": {
                    "title": candidate.article.title,
                    "url": candidate.article.url,
                    "published_date": candidate.article.published_date,
                },
            }
        )
        notes[word_id] = {
            "level": level,
            "headline_check": candidate.clues[level].headline_check,
            "features": dict(zip(reader.TOPICS, features, strict=True)),
            "predicted": dict(
                zip(
                    reader.TOPICS,
                    model.predict(np.array(features)).round(3).tolist(),
                    strict=True,
                )
            ),
        }
    puzzle = {
        "puzzle_id": puzzle_id,
        "news_date": date,
        "grid": grid.render(layout),
        "words": words,
        "plays": [],
    }
    return Draft(puzzle, notes)


def _observe(draft: Draft, plays: list[dict]) -> list[dict]:
    """Returns one row per word a persona tried, leaving out unreached words."""
    answers = {word["id"]: word["answer"] for word in draft.puzzle["words"]}
    rows = []
    for play in plays:
        tried: dict[str, bool] = {}
        for attempt in play["attempts"]:
            word_id = attempt["word"]
            correct = attempt["guess"] == answers[word_id]
            tried[word_id] = tried.get(word_id, False) or correct
        rows += [
            {
                "persona": play["persona"],
                "features": draft.notes[word_id]["features"][play["persona"]],
                "solved": solved,
            }
            for word_id, solved in tried.items()
        ]
    return rows


def _report(draft: Draft, plays: list[dict], state: State) -> str:
    """Describes the round for the reviewer."""
    lines = [
        f"{play['persona']}: solved {play['words_solved']} of "
        f"{grid.WORD_COUNT}{', gave up' if play['gave_up'] else ''}"
        for play in plays
    ]
    for word in draft.puzzle["words"]:
        note = draft.notes[word["id"]]
        lines.append(
            f"\n{word['id']} {word['answer']} ({word['topic']}, "
            f"{note['level']} clue): {word['clue']}"
        )
        for play in plays:
            guesses = [
                attempt["guess"] or "(blank)"
                for attempt in play["attempts"]
                if attempt["word"] == word["id"]
            ]
            read = reader.TOPICS[play["persona"]] == word["topic"]
            lines.append(
                f"  {play['persona']}{' (read the story)' if read else ''}: "
                f"{', '.join(guesses) or 'not reached'}"
            )
    rules = [f"{rule['id']}: {rule['text']}" for rule in state.rules]
    lines += ["\nCurrent rules:", *(rules or ["none"])]
    return "\n".join(lines)


def learn(
    client: llm.Client,
    stage: str,
    draft: Draft,
    plays: list[dict],
    state: State,
) -> tuple[State, dict]:
    """Updates the creator from one round of plays.

    Returns:
        The new state, and the changes in a form fit for the improvement log.
    """
    number = state.round + 1
    observations = state.observations + _observe(draft, plays)
    review = client.ask(
        stage=stage,
        model=llm.CREATOR_MODEL,
        system=_REVIEWER.format(limit=_MAX_NEW_RULES),
        user=_report(draft, plays, state),
        schema=_REVIEWER_SCHEMA,
        max_tokens=_REVIEWER_TOKENS,
        effort="medium",
    )
    reasons = {row["rule_id"]: row["reason"] for row in review["retired_rules"]}
    kept = [rule for rule in state.rules if rule["id"] not in reasons]
    retired = [
        {**rule, "reason": reasons[rule["id"]]}
        for rule in state.rules
        if rule["id"] in reasons
    ]
    backed = [
        row
        for row in review["new_rules"]
        if row["evidence"] and set(row["evidence"]) <= set(draft.notes)
    ]
    room = min(_MAX_NEW_RULES, _MAX_RULES - len(kept))
    added = [
        {
            "id": f"R{number}.{i}",
            "text": re.sub(r"^R\d+\.\d+:\s*", "", row["rule"].strip()),
            "evidence": row["evidence"],
        }
        for i, row in enumerate(backed[:room], start=1)
    ]
    learned = State(number, kept + added, observations)
    changes = {
        "diagnosis": review["diagnosis"],
        "solve_chances_before": _typical_chances(state),
        "solve_chances_after": _typical_chances(learned),
        "rules_added": added,
        "rules_retired": retired,
    }
    return learned, changes


def _typical_chances(state: State) -> dict[str, float]:
    """Summarises what the model believes about a medium clue."""
    model = state.model()
    kinds = {
        "read the full story": (True, 0.0),
        "did not read it, headlines give the answer": (False, 1.0),
        "did not read it, headlines do not help": (False, 0.0),
    }
    return {
        name: round(
            float(
                model.predict(
                    np.array(difficulty.describe(own, check, "medium"))
                )
            ),
            2,
        )
        for name, (own, check) in kinds.items()
    }
