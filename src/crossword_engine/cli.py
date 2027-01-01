"""Command line: uv run crossword {pilot,train,final}."""

import argparse
import json
import pathlib

from crossword_engine import engine


def main() -> None:
    """Runs one stage and prints its result."""
    parser = argparse.ArgumentParser(prog="crossword")
    parser.add_argument("stage", choices=engine.SPENDING_LIMITS_USD)
    stage = parser.parse_args().stage
    runner = engine.Engine(pathlib.Path.cwd(), stage)
    print(json.dumps(getattr(runner, stage)(), indent=2))
    print(f"Spent so far: ${runner.spent_usd():.3f}")
