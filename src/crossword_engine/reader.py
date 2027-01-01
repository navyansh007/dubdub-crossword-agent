"""Gives the player its personas: what each has read, and how it is asked."""

from collections.abc import Callable
import hashlib

from crossword_engine import llm
from crossword_engine import news
from crossword_engine import player

TOPICS = {
    "sports_fan": "sports",
    "entertainment_fan": "entertainment",
    "current_affairs_fan": "current_affairs",
}
_DESCRIPTIONS = {
    "sports_fan": "a sports fan who follows cricket, football and other sports",
    "entertainment_fan": "a fan of films, music and celebrities",
    "current_affairs_fan": "a follower of politics, business and technology",
}
_MAX_TOKENS = 4000
_ATTEMPTS = 3
_RETRY_OFFSET = 100
_SYSTEM = """You are {description}. You are solving a small news crossword.

Today you read these stories in full:

{stories}

You only glanced at these other headlines and did not open the stories:

{headlines}

Answer from what you read above, plus the general knowledge an ordinary person
like you has. Do not assume details of stories you did not open.

You will get the open clues. Each has a pattern with one character per letter:
known letters are shown and _ is unknown. For each clue give one word in
capital letters, with no spaces, that matches the pattern exactly, and your
confidence from 0 to 1. Be honest: use a low confidence for a guess. Use an
empty guess if nothing comes to mind. Never repeat a guess marked wrong."""
_SCHEMA = {
    "type": "object",
    "properties": {
        "guesses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "guess": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["id", "guess", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["guesses"],
    "additionalProperties": False,
}


def fingerprint() -> str:
    """Returns a hash that changes if the player's setup changes."""
    setup = [
        llm.PLAYER_MODEL,
        _SYSTEM,
        _SCHEMA,
        _DESCRIPTIONS,
        TOPICS,
        player.MISS_LIMITS,
        _MAX_TOKENS,
        _ATTEMPTS,
    ]
    return hashlib.sha256(repr(setup).encode()).hexdigest()[:12]


def _system_prompt(persona: str, articles: list[news.Article]) -> str:
    own = [a for a in articles if a.topic == TOPICS[persona]]
    others = [a for a in articles if a.topic != TOPICS[persona]]
    return _SYSTEM.format(
        description=_DESCRIPTIONS[persona],
        stories="\n\n".join(f"{a.title}\n{a.text}" for a in own),
        headlines="\n".join(f"- {a.title}" for a in others),
    )


def asker(
    client: llm.Client,
    stage: str,
    persona: str,
    articles: list[news.Article],
    replay: int = 0,
) -> Callable[[list[player.OpenClue]], list[player.Guess]]:
    """Returns the function a persona uses to answer open clues.

    The prompt asks for an entry for every clue, so a reply with no entries at
    all is a failed call and is asked again.
    """
    system = _system_prompt(persona, articles)

    def ask(clues: list[player.OpenClue]) -> list[player.Guess]:
        lines = [
            f"{clue.id} ({len(clue.pattern)} letters, {clue.pattern}): "
            f"{clue.text}"
            + (f" [wrong: {', '.join(clue.wrong)}]" if clue.wrong else "")
            for clue in clues
        ]
        for attempt in range(_ATTEMPTS):
            answer = client.ask(
                stage=stage,
                model=llm.PLAYER_MODEL,
                system=system,
                user="\n".join(lines),
                schema=_SCHEMA,
                max_tokens=_MAX_TOKENS,
                replay=replay + attempt * _RETRY_OFFSET,
            )
            if answer["guesses"]:
                break
        return [
            player.Guess(row["id"], row["guess"], row["confidence"])
            for row in answer["guesses"]
            if row["guess"].strip()
        ]

    return ask
