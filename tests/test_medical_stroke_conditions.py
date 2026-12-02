"""뇌졸중 낱말 갈래 조건 칸 고정(2026-12-02 과잉 크기 점검 T-1, BE docs/(2026-12-02) audit-ai-stroke-broad-overtrigger.md).

#381이 넓게 잡기로 바꾼 뒤 변이 M05·M07·M08·M12가 살아남았다 - 손·팔 거꾸로 어순(_STROKE_HAND_INV), 물건 떨어뜨림(_STROKE_DROP),
방향 없는 눈 안 보임(_STROKE_VISION_ONSET)의 "시작 낱말 필요" 칸과, 방향 있는 눈·시야(_STROKE_VISION)의 "조건 없음" 칸을
고정하는 문장이 없었다. 사용자 결정(2026-12-02 "지금대로 확정")대로 현재 동작을 고정만 한다.
"""
from __future__ import annotations

import pytest

from app.services import chat_keywords as ck
from app.services.chat_service import ChatService
from app.services.medical_llm_service import MedicalLlmService as M


def _router_ok(message: str) -> bool:
    route = {"route": "symptom", "emergency": False, "symptom_summary": message}
    return bool(ChatService._force_emergency(route, message).get("emergency"))


def _router_fail(message: str) -> bool:
    return bool(ChatService._force_emergency(ChatService._keyword_route(message), message).get("emergency"))


def _actions(message: str) -> list[str]:
    return [name for name, _ in M.emergency_action_sentences(message)]


# 시작 낱말이 없으면 응급이 아니다 - 조건 칸이 꺼지면(M05·M07·M08) 응급이 되는 꼴
NO_ONSET_NOT_STROKE = [
    # M05 _STROKE_HAND_INV: 힘·감각·기운이 앞에 오는 어순
    "힘이 손에 잘 안 들어가요",
    "기운이 팔에 없어요",
    "감각이 손에 무뎌요",
    # M07 _STROKE_DROP: 물건 떨어뜨림
    "컵을 떨어뜨렸어요",
    "설거지하다 그릇을 떨어뜨려서 깨졌어요",
    "휴대폰을 떨어뜨려 화면이 깨졌어요",
    # M08 _STROKE_VISION_ONSET: 방향 없는 눈 안 보임(백내장·노안이 흔하다)
    "눈이 잘 안 보여요",
    "밤에는 눈이 잘 안 보여요",
    "요즘 눈이 잘 안 보여서 신문을 못 읽어요",
]


@pytest.mark.parametrize("message", NO_ONSET_NOT_STROKE)
def test_conditioned_branch_without_onset_is_not_emergency(message) -> None:
    assert ck.stroke_signals(message) == [], message
    assert not _router_ok(message), message
    assert not _router_fail(message), message


# 대조: 같은 갈래에 시작 낱말이 붙으면 응급
ONSET_CONTRAST = [
    ("아까부터 감각이 손에 무뎌요", "뇌졸중:손팔"),
    ("갑자기 기운이 팔에 없어요", "뇌졸중:손팔"),
    ("좀 전에 젓가락을 떨어뜨렸어요", "뇌졸중:손팔"),
    ("자고 일어나니 눈이 잘 안 보여요", "뇌졸중:시야"),
]


@pytest.mark.parametrize(("message", "signal"), ONSET_CONTRAST)
def test_conditioned_branch_with_onset_is_emergency(message, signal) -> None:
    assert signal in ck.stroke_signals(message), message
    assert _router_ok(message) and _router_fail(message), message


# M12 _STROKE_VISION: 방향 있는 눈·시야 가림은 시작 낱말 없이도 응급(조건을 걸면 놓친다)
SIDED_VISION = [
    "왼쪽 눈이 안 보여요",
    "오른쪽 눈이 까맣게 안 보여요",
    "한쪽 눈이 흐릿하게 가려져요",
    "시야가 반쪽만 보여요",
    "아까부터 오른쪽 눈이 안 보여요",  # 대조: 시작 낱말이 붙어도 같다
]


@pytest.mark.parametrize("message", SIDED_VISION)
def test_sided_vision_is_emergency_without_onset(message) -> None:
    assert "뇌졸중:시야" in ck.stroke_signals(message), message
    assert _router_ok(message), message
    assert _router_fail(message), message
    assert "chest_stroke" in _actions(message), message
