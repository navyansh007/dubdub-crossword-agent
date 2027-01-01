"""The supplied checker must accept the supplied sample on this setup."""

import subprocess
import sys
from pathlib import Path

STARTER = Path(__file__).parents[1] / "starter"


def test_sample_puzzle_passes_checker():
    result = subprocess.run(
        [sys.executable, STARTER / "check_puzzle.py", STARTER / "sample_puzzle.json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
