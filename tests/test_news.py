"""Tests for news."""

from crossword_engine import news

_URL = "https://allindia.news/news/a-story/"

_EDITION = """
## India Sport (2 stories)

### First

- Section: India Sport
- Link: https://allindia.news/news/first/

### Quoted from another publisher

- Section: India Sport
- Link: https://elsewhere.com/second/

## World Sport (1 story)

### Third

- Section: World Sport
- Link: https://allindia.news/news/third/
"""


def _page(title="India win the series"):
    return f"""---
published: "2026-12-30T21:56:26+05:30"
---

# {title}

## Regular mode

### What happened

{"India won the final match. [1] [2] " * 40}

## Student mode

Simple words.

## Sources

1. [A](https://a.com) (A)
2. [B](https://b.com) (B)
"""


def test_shortlist_keeps_only_licensed_stories():
    assert news._shortlist(_EDITION)["sports"] == [
        "https://allindia.news/news/first/",
        "https://allindia.news/news/third/",
    ]


def test_story_is_cleaned():
    story = news._parse_story(_page(), "sports", _URL)
    assert story.published_date == "2026-12-30"
    assert "[" not in story.text
    assert "What happened" not in story.text
    assert "Simple words" not in story.text


def test_grim_story_is_skipped():
    page = _page("Two killed in stadium crush")
    assert news._parse_story(page, "sports", _URL) is None
