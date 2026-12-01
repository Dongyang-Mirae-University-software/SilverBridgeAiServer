"""2026-12-01 전체 점검 D 후속 - M-4 낙상·마비 문장에 집 관리 고정 문장 없음, M-5 우울 + 신체 증상이면 신체 증상 과를 덮지 않음."""
from __future__ import annotations

import pytest

from app.services import medical_llm_service as mls
from app.services.medical_llm_service import MedicalLlmService as M


def _rules(message: str) -> list[str]:
    return [name for name, _ in M.drug_direct_sentences(message, "")]


# ---- M-4: 낙상·마비·힘 빠짐·저림에는 "쉬고 냉찜질" 줄을 붙이지 않는다 -------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "넘어졌는데 허리가 아파요 집에서 어떻게 해요?",
        "넘어진 뒤로 어깨가 아파요 혼자 뭘 하면 돼요?",
        "미끄러져서 발목이 아파요 집에서 어떻게 해요?",
        "낙상 후 무릎이 아파요 집에서 뭘 하면 돼요?",
        "마비가 오고 무릎이 아파요 어떻게 해요?",
        "팔에 힘이 없고 어깨가 아파요 집에서 어떻게 해요?",
        "다리에 힘이 빠지고 무릎이 아파요 집에서 어떻게 해요?",
        "다리가 저리고 무릎이 아파요 집에서 어떻게 해요?",
        "허리가 아파서 못 일어나겠는데 집에서 어떻게 해요?",
    ],
)
def test_fall_or_weakness_has_no_joint_home_care(message) -> None:
    assert "joint_home_care" not in _rules(message)


@pytest.mark.parametrize(
    "message",
    ["무릎이 아파요 집에서 어떻게 해요?", "허리가 쑤셔요 혼자 뭘 하면 돼요?", "어깨가 결려요 집에서 어떻게 해요?"],
)
def test_plain_joint_pain_keeps_joint_home_care(message) -> None:
    assert "joint_home_care" in _rules(message)


@pytest.mark.parametrize(
    "message", ["다리가 저려요 찜질하면 돼요?", "한쪽 팔에 힘이 없는데 찜질 해도 돼요?", "마비된 다리에 찜질 해도 돼요?"]
)
def test_weakness_has_no_hot_cold_pack(message) -> None:
    assert "hot_cold_pack" not in _rules(message)


@pytest.mark.parametrize(
    "message",
    ["넘어져서 허리가 아픈데 찜질 해도 돼요?", "허리가 뻐근한데 찜질은 따뜻하게 해요 차갑게 해요?"],
)
def test_pack_question_keeps_hot_cold_pack(message) -> None:
    # 넘어진 뒤 찜질을 직접 물으면 답(다친 지 2~3일 안이면 차갑게)은 그대로 둔다.
    assert "hot_cold_pack" in _rules(message)


def test_numbness_still_gets_stroke_sign() -> None:
    assert "numbness_stroke_sign" in _rules("다리가 저리고 무릎이 아파요 집에서 어떻게 해요?")


# ---- M-5: 우울 + 신체 증상 호소면 신체 증상 과, 우울만이면 정신건강의학과 -------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "기운이 없고 우울한데 배가 계속 아파요 병원 어디 가야 해요?",
        "우울하고 무릎이 아파요 어떻게 해요?",
        "우울하고 소화가 안 돼요 어떡해요?",
        "엄마가 우울해하시고 허리가 아프다고 하세요 어떻게 해요?",
    ],
)
def test_depression_with_body_symptom_keeps_body_department(message) -> None:
    body = mls._symptom_department(message)
    assert body and body != "정신건강의학과"
    assert M.answer_department(message) == body
    # 정신건강의학과는 검사·상담 줄로 따로 안내된다.
    assert "정신건강의학과" in (M.depression_help_line(message, "답") or "")


def test_depression_with_body_symptom_without_department_does_not_override() -> None:
    message = "요즘 우울하고 가슴이 답답하고 숨이 차요 어떻게 해요?"
    assert M.answer_department(message) is None
    assert M.align_department("내과 진료를 권해드려요.", M.answer_department(message)) == ("내과 진료를 권해드려요.", False)


@pytest.mark.parametrize(
    "message",
    [
        "요즘 우울해서 잠을 못 자는데 어떻게 해요?",
        "우울해서 머리가 무거운데 어디로 가야 하나요?",
        "요즘 너무 우울해요 어떻게 해요?",
        "우울하고 입맛이 없어요 어떻게 해요?",
    ],
)
def test_depression_only_stays_psychiatry(message) -> None:
    assert M.answer_department(message) == "정신건강의학과"


def test_empty_advice_template_uses_body_department_for_depression_with_pain() -> None:
    out = M._normalize_payload(
        {"symptoms": "", "advice": ""}, "", "기운이 없고 우울한데 배가 계속 아파요 병원 어디 가야 해요?", "medical_advice", False
    )
    assert out["advice"].startswith("내과")


def test_crisis_not_depression_department_path() -> None:
    # 자해 신호는 위기 경로가 먼저 - 우울 진료과 분기를 타지 않는다.
    assert not M.is_depression_question("죽고 싶어요 우울하고 배가 아파요 어떻게 해요?")
