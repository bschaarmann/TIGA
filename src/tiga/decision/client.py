"""Clients for System One decision models (TypeSafe Jev) and a gold-standard oracle."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 529})


class DecisionModelError(RuntimeError):
    """The decision model could not answer a request."""


@dataclass(frozen=True)
class ChoiceQuestion:
    instructions: str
    criteria: Mapping[str, str | None]
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def payload(self) -> dict[str, Any]:
        return {
            "type": "choice",
            "instructions": self.instructions,
            "criteria": dict(self.criteria),
        }


@dataclass(frozen=True)
class NoulQuestion:
    instructions: str
    criteria: Mapping[str, str] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "noul", "instructions": self.instructions}
        if self.criteria:
            payload["criteria"] = dict(self.criteria)
        return payload


@dataclass(frozen=True)
class ScoreQuestion:
    instructions: str
    criteria: Sequence[str]
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def payload(self) -> dict[str, Any]:
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": list(self.criteria),
        }


Question = ChoiceQuestion | NoulQuestion | ScoreQuestion


@dataclass(frozen=True)
class ChoiceAnswer:
    choice: str
    probabilities: Mapping[str, float]
    confidence: float

    @property
    def probability(self) -> float:
        return float(self.probabilities.get(self.choice, 0.0))


@dataclass(frozen=True)
class NoulAnswer:
    probability: float


@dataclass(frozen=True)
class ScoreAnswer:
    score: float
    probabilities: Mapping[str, float]
    confidence: float


Answer = ChoiceAnswer | NoulAnswer | ScoreAnswer


@dataclass(frozen=True)
class DecisionResponse:
    answers: Mapping[str, Answer]
    model: str
    input_tokens: int = 0
    latency_seconds: float = 0.0


class DecisionClient(Protocol):
    def ask(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Question],
    ) -> DecisionResponse: ...


def _parse_answer(question_id: str, raw: Mapping[str, Any]) -> Answer:
    answer_type = raw.get("type")
    if answer_type == "choice":
        return ChoiceAnswer(
            choice=str(raw["choice"]),
            probabilities={str(k): float(v) for k, v in raw["probabilities"].items()},
            confidence=float(raw.get("confidence", 0.0)),
        )
    if answer_type == "noul":
        return NoulAnswer(probability=float(raw["noul"]))
    if answer_type == "score":
        return ScoreAnswer(
            score=float(raw["score"]),
            probabilities={str(k): float(v) for k, v in raw["probabilities"].items()},
            confidence=float(raw.get("confidence", 0.0)),
        )
    raise DecisionModelError(
        f"Unsupported answer type {answer_type!r} for question {question_id!r}"
    )


class JevClient:
    """HTTP client for TypeSafe's ``POST /v1/systemone`` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 5,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.model = model
        self.max_retries = max_retries
        self._sleep = sleep
        self._client = http_client or httpx.Client(timeout=timeout_seconds)
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def ask(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Question],
    ) -> DecisionResponse:
        if not questions:
            raise ValueError("At least one question is required")
        body = {
            "model": self.model,
            "state": state,
            "questions": {key: question.payload() for key, question in questions.items()},
        }
        content = json.dumps(body, ensure_ascii=False).encode("utf-8")
        started_at = time.perf_counter()
        attempt = 0
        while True:
            try:
                response = self._client.post(
                    self.url, content=content, headers=self._headers
                )
            except httpx.TransportError as error:
                if attempt >= self.max_retries:
                    raise DecisionModelError(f"Jev request failed: {error}") from error
                self._backoff(attempt, str(error))
                attempt += 1
                continue
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._backoff(attempt, f"HTTP {response.status_code}")
                attempt += 1
                continue
            if response.status_code != 200:
                raise DecisionModelError(
                    f"Jev request failed with HTTP {response.status_code}: "
                    f"{response.text[:500]}"
                )
            break

        payload = response.json()
        raw_answers = payload.get("answers") or {}
        missing = set(questions) - set(raw_answers)
        if missing:
            raise DecisionModelError(f"Jev response lacks answers for {sorted(missing)}")
        usage = payload.get("usage") or {}
        return DecisionResponse(
            answers={
                key: _parse_answer(key, raw_answers[key]) for key in questions
            },
            model=str(payload.get("model", self.model)),
            input_tokens=int(usage.get("input_tokens", 0) or 0),
            latency_seconds=time.perf_counter() - started_at,
        )

    def _backoff(self, attempt: int, reason: str) -> None:
        delay = min(30.0, 0.5 * 2**attempt) * (1 + random.random() * 0.25)
        logger.warning("Jev request retry %d after %s (%.2fs)", attempt + 1, reason, delay)
        self._sleep(delay)


class OracleClient:
    """Answers decision questions from a gold taxonomy.

    The oracle reads each question's ``meta`` (never sent to Jev) and is used for
    unit tests, pipeline smoke runs without API access, and as an upper bound.
    """

    model = "oracle"

    def __init__(self, relations: Sequence[tuple[str, str]], root: str) -> None:
        self.root = root
        self.parent: dict[str, str] = {}
        for parent, child in relations:
            self.parent[child] = parent

    def ancestors(self, term: str) -> list[str]:
        result: list[str] = []
        seen = {term}
        current = term
        while current in self.parent:
            current = self.parent[current]
            if current in seen:
                break
            seen.add(current)
            result.append(current)
        if self.root not in result and term != self.root:
            result.append(self.root)
        return result

    def is_a(self, child: str, parent: str) -> bool:
        return parent in self.ancestors(child)

    def depth(self, term: str) -> int:
        return len(self.ancestors(term))

    def ask(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Question],
    ) -> DecisionResponse:
        answers: dict[str, Answer] = {}
        for key, question in questions.items():
            kind = question.meta.get("kind")
            if kind in {"place", "branch"} and isinstance(question, ChoiceQuestion):
                answers[key] = self._place(question)
            elif kind == "is_a" and isinstance(question, NoulQuestion):
                child, parent = question.meta["child"], question.meta["parent"]
                answers[key] = NoulAnswer(1.0 if self.is_a(child, parent) else 0.0)
            elif kind == "generality" and isinstance(question, ScoreQuestion):
                levels = len(question.criteria)
                level = min(self.depth(question.meta["term"]), levels - 1)
                answers[key] = ScoreAnswer(
                    score=float(level),
                    probabilities={str(i): float(i == level) for i in range(levels)},
                    confidence=1.0,
                )
            else:
                raise DecisionModelError(f"Oracle cannot answer question {key!r}")
        return DecisionResponse(answers=answers, model=self.model)

    def _place(self, question: ChoiceQuestion) -> ChoiceAnswer:
        term = question.meta["term"]
        option_names: Mapping[str, str] = question.meta["option_names"]
        ancestors = self.ancestors(term)
        here_key = question.meta.get("here_key")
        candidates = [
            (ancestors.index(name), key)
            for key, name in option_names.items()
            if name in ancestors
        ]
        if candidates:
            chosen = min(candidates)[1]
        elif here_key is not None:
            chosen = here_key
        else:
            chosen = next(iter(question.criteria))
        return ChoiceAnswer(
            choice=chosen,
            probabilities={key: float(key == chosen) for key in question.criteria},
            confidence=1.0,
        )
