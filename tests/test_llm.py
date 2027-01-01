"""Tests for llm."""

import pytest

from crossword_engine import llm


def _ask(client, replay=0):
    return client.ask(
        stage="test",
        model=llm.PLAYER_MODEL,
        system="system",
        user="user",
        schema={},
        max_tokens=1000,
        replay=replay,
    )


def test_repeated_call_is_free_after_restart(tmp_path):
    sent = []

    def send(request):
        sent.append(request)
        return '{"ok": true}', 1000, 100

    _ask(llm.Client(tmp_path, send))
    assert _ask(llm.Client(tmp_path, send)) == {"ok": True}
    assert len(sent) == 1
    client = llm.Client(tmp_path, send)
    _ask(client, replay=1)
    assert len(sent) == 2
    expected = 2 * (1000 * 0.17 + 100 * 0.36) / 1e6
    assert client.spent_usd() == pytest.approx(expected)


def test_call_over_limit_is_not_sent(tmp_path):
    sent = []
    client = llm.Client(tmp_path, sent.append, limit_usd=0.0001)
    with pytest.raises(llm.BudgetExceededError):
        _ask(client)
    assert not sent


def test_failed_call_stays_reserved(tmp_path):
    def send(request):
        raise TimeoutError

    client = llm.Client(tmp_path, send)
    with pytest.raises(TimeoutError):
        _ask(client)
    assert client.spent_usd() > 0


def test_invalid_json_is_retried(tmp_path):
    answers = iter(["", '{"ok": true}'])
    client = llm.Client(tmp_path, lambda _: (next(answers), 1000, 100))
    assert _ask(client) == {"ok": True}
    expected = 2 * (1000 * 0.17 + 100 * 0.36) / 1e6
    assert client.spent_usd() == pytest.approx(expected)
