"""2026-12-01 AI #371 후속 - 손목·발목의 "목"을 목(이비인후과·기침 경고 cough_red_flag)으로 보지 않는다. 진짜 목 문장은 그대로."""
from __future__ import annotations

import time

import pytest

from app.services import chat_keywords as ck
from app.services.medical_llm_service import MedicalLlmService as M


def _rules(message: str) -> list[str]:
    return [name for name, _ in M.drug_direct_sentences(message, "")]


@pytest.mark.parametrize(
    "message",
    ["손목이 아파요", "발목이 아파요", "발목을 삐었어요", "손목 터널 증후군", "손목이 시큰해요", "발목이 부었어요"],
)
def test_wrist_ankle_is_not_neck(message) -> None:
    assert "cough_red_flag" not in _rules(message)
    assert M.answer_department(message) == "정형외과"
    assert ck.symptom_department(message) != "이비인후과"


@pytest.mark.parametrize("message", ["목이 아파요", "목감기", "목이 따가워요", "목구멍이 부었어요", "목소리가 안 나와요"])
def test_real_neck_keeps_ent(message) -> None:
    assert ck.symptom_department(message) == "이비인후과"


@pytest.mark.parametrize("message", ["목이 아파요", "목감기", "기침이 나고 목이 따가워요"])
def test_real_neck_keeps_cough_red_flag(message) -> None:
    assert "cough_red_flag" in _rules(message)


def test_crutch_is_not_neck() -> None:
    assert ck.symptom_department("목발 짚고 다니는데 겨드랑이가 아파요") is None


def test_wrist_counts_as_one_symptom_noun() -> None:
    assert set(ck.FOLLOWUP_SYMPTOM_NOUN.findall("손목이아파요")) == {"손"}
    assert set(ck.FOLLOWUP_SYMPTOM_NOUN.findall("목이아파요")) == {"목"}


def test_long_input_is_fast() -> None:
    text = ("손목 발목 목이 아파요 " * 3000)[:40000]
    start = time.perf_counter()
    ck.symptom_department(text)
    M.drug_direct_sentences(text, "")
    assert time.perf_counter() - start < 2.0
