"""Fetches one day's stories from AllIndia.news (CC BY 4.0)."""

from concurrent import futures
import dataclasses
import itertools
import json
import pathlib
import re

import httpx

TOPIC_SECTIONS = {
    "sports": ("India Sport", "World Sport"),
    "entertainment": ("Entertainment",),
    "current_affairs": ("India", "World", "Business", "Tech"),
}
_SITE = "https://allindia.news"
_HEADERS = {"User-Agent": "news-crossword/0.1"}
_STORIES_PER_TOPIC = 8
_BATCH = 10
_MIN_WORDS = 120
_CONNECTIONS = 3
_GRIM = re.compile(
    r"\b(dea(d|th|ths)|die[sd]?|dying|kill\w*|murder\w*|rap(e|ed|ist)|suicide"
    r"|assault\w*|molest\w*|abus\w+|tortur\w+|crash\w*|blast|fatal\w*|funeral"
    r"|victims?|corpse|bod(y|ies) found|stab\w*|shot|drown\w*|terror\w*)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class Article:
    """A news story.

    Attributes:
        topic: A key of TOPIC_SECTIONS.
        title: The headline.
        url: Public address of the story.
        published_date: ISO date of publication in India.
        text: The body, without citations.
    """

    topic: str
    title: str
    url: str
    published_date: str
    text: str


def _shortlist(edition: str) -> dict[str, list[str]]:
    """Returns story addresses by topic, alternating between sections."""
    by_section: dict[str, list[str]] = {}
    for item in edition.split("\n### ")[1:]:
        section = re.search(r"^- Section: (.+)$", item, re.MULTILINE)
        link = re.search(rf"^- Link: ({_SITE}/news/\S+/)$", item, re.MULTILINE)
        if section and link:
            by_section.setdefault(section[1].strip(), []).append(link[1])
    shortlist = {}
    for topic, sections in TOPIC_SECTIONS.items():
        columns = [by_section.get(section, []) for section in sections]
        rows = itertools.zip_longest(*columns)
        urls = dict.fromkeys(url for row in rows for url in row if url)
        shortlist[topic] = list(urls)
    return shortlist


def _parse_story(page: str, topic: str, url: str) -> Article | None:
    """Returns the story, or None if it is undated, too short or grim."""
    title = re.search(r"^# (.+)$", page, re.MULTILINE)
    date = re.search(r'^published: "(\d{4}-\d\d-\d\d)', page, re.MULTILINE)
    body = re.search(
        r"^## Regular mode\n(.+?)(?=^## )", page, re.MULTILINE | re.DOTALL
    )
    if not (title and date and body):
        return None
    text = re.sub(r"\s*\[\d+\]|^#+ .*$", "", body[1], flags=re.MULTILINE)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    if len(text.split()) < _MIN_WORDS or _GRIM.search(title[1]):
        return None
    return Article(topic, title[1].strip(), url, date[1], text)


def fetch_day(date: str, folder: pathlib.Path) -> list[Article]:
    """Returns up to eight of the day's stories for each topic.

    The result is saved, so later calls for the same date read the same
    stories without using the network.

    Args:
        date: ISO date.
        folder: Where the days are saved.
    """
    saved = folder / f"{date}.json"
    if saved.exists():
        return [Article(**row) for row in json.loads(saved.read_text())]
    transport = httpx.HTTPTransport(retries=3)
    with (
        httpx.Client(
            headers=_HEADERS, timeout=30, transport=transport
        ) as client,
        futures.ThreadPoolExecutor(_CONNECTIONS) as pool,
    ):

        def read(url: str) -> str:
            return client.get(f"{url}index.md").raise_for_status().text

        def read_story(topic: str, url: str) -> Article | None:
            try:
                return _parse_story(read(url), topic, url)
            except httpx.HTTPError:
                return None

        chosen = []
        edition = read(f"{_SITE}/{date.replace('-', '/')}/")
        for topic, urls in _shortlist(edition).items():
            stories = []
            for batch in itertools.batched(urls, _BATCH):
                found = pool.map(read_story, itertools.repeat(topic), batch)
                stories += [s for s in found if s and s.published_date == date]
                if len(stories) >= _STORIES_PER_TOPIC:
                    break
            chosen += stories[:_STORIES_PER_TOPIC]
    folder.mkdir(parents=True, exist_ok=True)
    rows = [dataclasses.asdict(story) for story in chosen]
    saved.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    return chosen
