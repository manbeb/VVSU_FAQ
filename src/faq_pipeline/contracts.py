"""Контракты данных между этапами пайплайна.

Правило: LLM возвращает JSON строго этой формы. Ссылки на utterance_id и chunk_id
валидируются — галлюцинация ссылки означает отбраковку элемента, а не доверие модели.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

STATUSES = ("draft", "needs_review", "verified", "published", "rejected", "archived")


class ContractError(ValueError):
    """Нарушение контракта: невалидный JSON или отсутствующие обязательные поля."""


def parse_json(raw: str) -> Any:
    """LLM любит ```json-ограждения и преамбулы. Достаём полезную нагрузку."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, flags=re.S)
        if not m:
            raise ContractError("no JSON object in LLM output")
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise ContractError(f"malformed JSON: {e}") from e


def _require(d: dict, keys: tuple[str, ...]) -> None:
    if not isinstance(d, dict):
        raise ContractError(f"expected object, got {type(d).__name__}")
    missing = [k for k in keys if k not in d]
    if missing:
        raise ContractError(f"missing keys: {missing}")


def normalize_question(q: str) -> str:
    """Нормализация для дедупликации и question_key (ё -> е обязательно для русского)."""
    q = unicodedata.normalize("NFKC", q).lower().replace("ё", "е")
    q = re.sub(r"[^\w\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def question_key(q: str) -> str:
    """Естественный ключ для идемпотентного upsert (faq.faq_item.question_key UNIQUE)."""
    return hashlib.sha256(normalize_question(q).encode("utf-8")).hexdigest()


@dataclass
class Intent:
    intent_id: str
    call_id: str
    text: str
    question: str
    topic_hint: str
    evidence_utterance_ids: list[str]
    answer_utterance_ids: list[str] = field(default_factory=list)
    answered: bool = False
    is_out_of_scope: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FAQItem:
    topic: str
    question: str
    answer: str
    source_call_ids: list[str]
    confidence_score: float
    citations: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    status: str = "draft"
    conflicts: list[str] = field(default_factory=list)
    cluster_id: int | None = None
    support: int = 0

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ContractError(f"bad status: {self.status}")
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ContractError(f"confidence out of range: {self.confidence_score}")
        if not self.question.strip():
            raise ContractError("empty question")
        if self.support < 0:
            raise ContractError("negative support")

    @property
    def question_key(self) -> str:
        return question_key(self.question)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["question_key"] = self.question_key
        return d


def validate_intents(payload: Any, call_id: str, valid_utterance_ids: set[str]) -> list[Intent]:
    """Интенты от LLM. Отбрасываем элементы со ссылками на несуществующие реплики."""
    _require(payload, ("intents",))
    if not isinstance(payload["intents"], list):
        raise ContractError("intents must be a list")

    out: list[Intent] = []
    for i, it in enumerate(payload["intents"]):
        _require(it, ("text", "question", "topic_hint", "evidence_utterance_ids"))
        evidence = [u for u in it["evidence_utterance_ids"] if u in valid_utterance_ids]
        if not evidence:
            continue
        out.append(
            Intent(
                intent_id=f"{call_id}:{i}",
                call_id=call_id,
                text=str(it["text"]).strip(),
                question=str(it["question"]).strip(),
                topic_hint=str(it["topic_hint"]).strip(),
                evidence_utterance_ids=evidence,
                answer_utterance_ids=[
                    u for u in it.get("answer_utterance_ids", []) if u in valid_utterance_ids
                ],
                answered=bool(it.get("answered", False)),
                is_out_of_scope=bool(it.get("is_out_of_scope", False)),
            )
        )
    return out


def validate_faq_payload(payload: Any, valid_chunk_ids: set[str]) -> dict:
    """Ответ генератора. Цитаты фильтруем по реально извлечённым чанкам правил."""
    _require(payload, ("question", "answer", "citations", "grounded", "conflicts"))
    if not isinstance(payload["citations"], list):
        raise ContractError("citations must be a list")
    payload = dict(payload)
    payload["citations"] = [c for c in payload["citations"] if c in valid_chunk_ids]
    payload["conflicts"] = list(payload.get("conflicts") or [])
    payload["missing_evidence"] = list(payload.get("missing_evidence") or [])
    payload["grounded"] = bool(payload["grounded"]) and bool(payload["citations"])
    return payload