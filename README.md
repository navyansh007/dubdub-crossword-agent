# Crossword engine that learns

Two agents. The **creator** turns one day's news into a 9×9 crossword with 8
connected words. The **player** solves it as three personas: a sports fan, an
entertainment fan and a current affairs fan. The target is for each persona to
solve 5 or 6 of the 8 words. After each puzzle the creator updates itself, using
only how the player played.

![The engine reading one day's news, writing and testing clues, building a grid,
being played by three personas, and learning over five
rounds](docs/demo.gif)

This is a real run, replayed from the saved files: every clue, grid, guess and
number comes from `runs/`. Black words can be found from the headlines. Red words
need the full story, so mostly one fan can solve them.
[Watch it as a video](docs/demo.mp4) to pause it.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run crossword train   # 5 rounds on 5 days, updating the creator each time
uv run crossword final   # puzzles for 3 unseen days, trained and untrained
uv run pytest
uv run python starter/check_puzzle.py runs/final/final-?.json
```

These commands replay the saved model replies in `runs/llm_cache`, so they give
the committed results without an API key and at no cost. To make new calls, copy
`.env.example` to `.env`, add a Groq key, and delete `runs/llm_cache` and
`runs/ledger.jsonl`. A full run costs about $0.60. The client refuses any call
that could take total spending past $0.90.

## How it works

1. **News.** 24 stories for the day, 8 per topic.
2. **Writing.** `gpt-oss-120b` suggests answers and writes three clues for each:
   oblique, medium and direct.
3. **Checking.** The same model tries every clue without seeing the answer.
   Clues it cannot solve from the full stories are dropped. It then tries the
   rest from the headlines alone, which shows who else could solve them.
4. **Assembly.** Code searches grids and clue levels for the set most likely to
   put all three personas on 5 or 6.
5. **Play.** `gpt-oss-20b` plays each persona. Its prompt holds the full stories
   on its own topic and only the headlines of the rest. It never sees answers.
6. **Learning.** A Bayesian logistic model of who solves what is refitted on all
   plays so far. A reviewer then adds or retires clue-writing rules.

The player's prompt, model and settings are hashed as `player` in the logs, which
shows that it stayed the same in every round.

## Results

Players on target (5 or 6 words solved) on three unseen days, with the same news
and the same player:

| | Trained creator | Untrained creator |
| --- | --- | --- |
| First plays, as submitted | 8 of 9 | 2 of 9 |
| All plays, three per puzzle | 22 of 27 | 7 of 27 |

This is three puzzles per creator, so it is good evidence rather than proof.
[One page](docs/one_page.pdf) covers the choices, results and limits.

See `runs/train/improvement_log.json` for each round's scores and changes, and
`runs/final/comparison.json` for the trained and untrained creators on the same
unseen days.

`runs/first_attempt/` is an earlier training run that did not improve. It is kept
because its failures led to the headline check and a corrected reviewer prompt.

## Layout

| Path | Contents |
| --- | --- |
| `src/crossword_engine/` | The engine |
| `tests/` | Offline tests, including a full run with a scripted model |
| `starter/` | Checker and sample supplied with the assignment |
| `data/news/` | The stories used |
| `docs/demo/` | Source of the animation above |
| `runs/` | Puzzles, creator states, logs and saved model replies |

To rebuild the animation after new runs (needs Google Chrome and ffmpeg):

```bash
uv run python docs/demo/export.py
uv run docs/demo/render.py
```

To rebuild the one page, open `docs/one_page.html` in Chrome and print it to PDF.

## News credit

Stories are by [AllIndia.news](https://allindia.news/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were shortened to
the main text, with citation marks removed. Every puzzle word links to its story.
