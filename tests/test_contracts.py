import pytest

from faq_pipeline.contracts import (
    ContractError,
    FAQItem,
    normalize_question,
    parse_json,
    question_key,
    validate_faq_payload,
    validate_intents,
)


def test_parse_json_strips_fences_and_preamble():
    raw = 'Вот результат:\n```json\n{"intents": []}\n```'
    assert parse_json(raw) == {"intents": []}


def test_parse_json_raises_on_garbage():
    with pytest.raises(ContractError):
        parse_json("модель отказалась отвечать")


def test_intents_drop_hallucinated_references():
    payload = {"intents": [
        {"text": "a", "question": "q1", "topic_hint": "t", "evidence_utterance_ids": ["u1"]},
        {"text": "b", "question": "q2", "topic_hint": "t", "evidence_utterance_ids": ["ghost"]},
    ]}
    out = validate_intents(payload, "c1", {"u1", "u2"})
    assert len(out) == 1
    assert out[0].intent_id == "c1:0"


def test_intents_require_intents_key():
    with pytest.raises(ContractError):
        validate_intents({}, "c1", set())


def test_question_key_normalizes_yo_and_punctuation():
    assert normalize_question("Ещё про ОБЩЕЖИТИЕ?!") == "еще про общежитие"
    assert question_key("Ещё про общежитие?") == question_key("еще про общежитие")


def test_faq_item_validates_status_and_confidence():
    with pytest.raises(ContractError):
        FAQItem("t", "q", "a", ["c1"], 0.9, status="опубликовано")
    with pytest.raises(ContractError):
        FAQItem("t", "q", "a", ["c1"], 1.5)


def test_faq_payload_filters_fake_citations():
    payload = {"question": "q", "answer": "a", "citations": ["real", "fake"],
               "grounded": True, "conflicts": []}
    out = validate_faq_payload(payload, {"real"})
    assert out["citations"] == ["real"] and out["grounded"] is True


def test_faq_payload_without_citations_is_not_grounded():
    payload = {"question": "q", "answer": "a", "citations": ["fake"],
               "grounded": True, "conflicts": []}
    out = validate_faq_payload(payload, {"real"})
    assert out["grounded"] is False