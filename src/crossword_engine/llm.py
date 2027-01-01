"""Calls Groq through a response cache and a hard spending limit."""

from collections.abc import Callable
import hashlib
import json
import pathlib
import threading
import uuid

import dotenv
import groq

CREATOR_MODEL = "openai/gpt-oss-120b"
PLAYER_MODEL = "openai/gpt-oss-20b"
HARD_LIMIT_USD = 0.90
_USD_PER_MILLION_TOKENS = {
    CREATOR_MODEL: (0.33, 0.71),
    PLAYER_MODEL: (0.17, 0.36),
}
_MIN_CHARS_PER_TOKEN = 2
_ATTEMPTS = 3

Sender = Callable[[dict], tuple[str, int, int]]


class BudgetExceededError(RuntimeError):
    """Raised when a call could push spending past the limit."""


def _cost(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = _USD_PER_MILLION_TOKENS[model]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def _send_to_groq(request: dict) -> tuple[str, int, int]:
    dotenv.load_dotenv()
    response = groq.Groq(max_retries=5).chat.completions.create(**request)
    usage = response.usage
    content = response.choices[0].message.content
    return content or "", usage.prompt_tokens, usage.completion_tokens


class Client:
    """Makes structured Groq calls that are never paid for twice.

    The worst-case cost is reserved on disk before each call and replaced by
    the real cost afterwards. A call that fails keeps its reservation, because
    it may still have been billed.
    """

    def __init__(
        self,
        folder: pathlib.Path,
        send: Sender = _send_to_groq,
        limit_usd: float = HARD_LIMIT_USD,
    ):
        """Initializes the client.

        Args:
            folder: Where the cache and the ledger are kept.
            send: Performs a request. Tests replace it to avoid real calls.
            limit_usd: Spending limit, capped at HARD_LIMIT_USD.
        """
        self._cache = folder / "llm_cache"
        self._ledger = folder / "ledger.jsonl"
        self._send = send
        self._limit_usd = min(limit_usd, HARD_LIMIT_USD)
        self._lock = threading.Lock()
        self._cache.mkdir(parents=True, exist_ok=True)

    def spent_usd(self) -> float:
        """Returns total spending, including unresolved reservations."""
        if not self._ledger.exists():
            return 0.0
        rows = map(json.loads, self._ledger.read_text().splitlines())
        return sum({row["id"]: row["usd"] for row in rows}.values())

    def _record(self, **row) -> None:
        with self._ledger.open("a") as ledger:
            ledger.write(json.dumps(row) + "\n")

    def ask(
        self,
        stage: str,
        model: str,
        system: str,
        user: str,
        schema: dict,
        max_tokens: int,
        effort: str = "low",
        replay: int = 0,
    ) -> dict:
        """Returns the model's answer as an object matching the schema.

        Args:
            stage: Label for the ledger, such as "train".
            model: Groq model id.
            system: System prompt.
            user: User prompt.
            schema: JSON schema, enforced by Groq's strict mode.
            max_tokens: Limit on reasoning and output tokens together.
            effort: How long the model reasons: low, medium or high.
            replay: Change this to get a fresh answer to the same prompt.

        Raises:
            BudgetExceededError: If the call could pass the spending limit.
        """
        request = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": schema,
                },
            },
            "reasoning_effort": effort,
            "max_completion_tokens": max_tokens,
        }
        body = json.dumps([request, replay], sort_keys=True)
        cached = (
            self._cache / f"{hashlib.sha256(body.encode()).hexdigest()}.json"
        )
        if cached.exists():
            return json.loads(cached.read_text())

        answer = self._request_json(request, {"stage": stage, "model": model})
        cached.write_text(json.dumps(answer))
        return answer

    def _request_json(self, request: dict, labels: dict) -> dict:
        """Sends a request, trying again if the answer is not valid JSON."""
        for attempt in range(_ATTEMPTS):
            try:
                return json.loads(self._request(request, labels))
            except (groq.BadRequestError, json.JSONDecodeError):
                if attempt == _ATTEMPTS - 1:
                    raise
        raise AssertionError("unreachable")

    def _request(self, request: dict, labels: dict) -> str:
        model = request["model"]
        tokens = len(json.dumps(request)) // _MIN_CHARS_PER_TOKEN
        worst = _cost(model, tokens, request["max_completion_tokens"])
        call = {"id": uuid.uuid4().hex, **labels}
        with self._lock:
            spent = self.spent_usd()
            if spent + worst > self._limit_usd:
                raise BudgetExceededError(
                    f"${spent:.3f} spent; this call could add ${worst:.3f}"
                )
            self._record(**call, usd=worst, state="reserved")
        content, tokens_in, tokens_out = self._send(request)
        with self._lock:
            self._record(
                **call,
                usd=_cost(model, tokens_in, tokens_out),
                state="done",
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
        return content
