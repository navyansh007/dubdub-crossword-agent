# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright"]
# ///
"""Renders the demo page to docs/demo.gif and docs/demo.mp4.

Needs Google Chrome and ffmpeg. Usage: uv run docs/demo/render.py
"""

import base64
import pathlib
import subprocess
import tempfile

from playwright import sync_api

_FOLDER = pathlib.Path(__file__).parent
_FRAMES_PER_SECOND = 20
_CAPTURE = """time => {
  render(time);
  return document.getElementById('stage').toDataURL('image/png');
}"""
_PALETTE = (
    "split[a][b];[a]palettegen=max_colors=32:stats_mode=full[p];"
    "[b][p]paletteuse=dither=none:diff_mode=rectangle"
)


def _encode(frames: str, output: pathlib.Path, *options: str) -> None:
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    command += ["-framerate", str(_FRAMES_PER_SECOND), "-i", frames]
    subprocess.run([*command, *options, str(output)], check=True)


def main() -> None:
    """Captures every frame and encodes both files."""
    with tempfile.TemporaryDirectory() as folder:
        frames = pathlib.Path(folder)
        with sync_api.sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome")
            page = browser.new_page()
            page.goto(f"{(_FOLDER / 'index.html').as_uri()}#capture")
            count = int(page.evaluate("DURATION") * _FRAMES_PER_SECOND)
            for i in range(count):
                image = page.evaluate(_CAPTURE, i / _FRAMES_PER_SECOND)
                data = base64.b64decode(image.partition(",")[2])
                (frames / f"{i:04}.png").write_bytes(data)
            browser.close()
        pattern = str(frames / "%04d.png")
        target = _FOLDER.parent / "demo"
        _encode(
            pattern, target.with_suffix(".gif"), "-filter_complex", _PALETTE
        )
        _encode(
            pattern,
            target.with_suffix(".mp4"),
            *("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white"),
            *("-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart"),
        )


if __name__ == "__main__":
    main()
