# Crossword engine that learns

Two agents: a creator that turns one day's news into a 9×9, 8-word crossword, and a
player that solves it as three personas. The creator improves itself between rounds
using only how the player played.

Status: project setup. The agents are not built yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # add your Groq API key
uv run pytest
```

## Layout

| Path | Contents |
| --- | --- |
| `src/crossword_engine/` | Creator, player and improvement loop |
| `starter/` | Puzzle checker and sample supplied with the assignment |
| `data/` | Local news cache, not committed |
| `runs/` | Puzzles and improvement logs written by the code |
| `tests/` | Tests |
