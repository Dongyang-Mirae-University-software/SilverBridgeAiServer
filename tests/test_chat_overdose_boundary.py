"""과다 복용 응급 경계 보강(2026-12-01, H-1 재점검 FAIL - BE docs/(2026-11-30) audit-ai-overdose-emergency-recheck.md N-1~N-5·Y-1·T-1).

#367 규칙의 경계에서 119 안내가 다시 지워졌다: 약 이름과 "N개" 사이 부사(N-1), "개"를 받는 약 목록이 위험 약 목록과 갈라짐(N-1'),
평소 복용 제외에 상한이 없어 "저녁 약 20알"까지 뺌(N-2, #366 대비 회귀), 습관 낱말이 문장 어디에 있든 "먹고" 수량을 뺌(N-3),
용법 창이 "인데·했는데"에서 끊기지 않음(N-4), 인슐린 주사 말 뒤의 실수를 못 봄(N-5).
사용자 결정(2026-12-01): ① 실수로·잘못·일주일치·며칠치가 있거나 10알 이상·3봉지/3포 이상이면 평소 복용 제외를 걸지 않는다
② 마약성 진통제(트라마돌·울트라셋·코데인·옥시코돈)는 이름 있는 약(위험 약 아님), 오타는 넣지 않는다 ③ "N알씩"은 그대로 용법.
모델·유료 API는 부르지 않는다(가짜 로더·가짜 라우터).
"""
from __future__ import annotations

import pytest

from app.services import chat_keywords as kw
from app.services import chat_service as cs
from app.services.medical_llm_service import MedicalLlmService
from tests.test_chat_carer_legacy_and_dept_info import _guardian, _ward, flow  # noqa: F401
from tests.test_chat_followup_question import env  # noqa: F401
from tests.test_chat_overdose_emergency import MODEL_119, OVERDOSE_ACTION, _gen

# 재점검 놓침(N-1~N-5·Y-1)과 변이 표본이 지나지 않던 분기 - 응급이어야 한다.
MISSED = {
    "N-1 사이 부사": [
        "수면제를 아까 5개 먹었는데 괜찮나요",
        "약을 한 5개쯤 먹었어요",
        "수면제 한 5개 먹었어요",
        "엄마가 수면유도제를 방금 7개 드셨어요",
    ],
    "N-1' 개 단위 약 이름": [
        "메트폴민 5개 먹었어요", "클로나제팜 5개 먹었어요", "자디앙 5개 먹었어요", "포시가 5개 먹었어요", "엘리퀴스 5개 먹었어요",
        "인슐린 5개 맞았어요",
    ],
    "N-2 평소 복용 상한(결정 1)": [
        "저녁 약 20알 먹었는데 괜찮나요",
        "식후 약을 30알 먹었어요",
        "자기 전 약을 실수로 세 봉지 먹었어요",
        "아침 약을 한 번에 3봉지 먹었어요",
        "병원에서 준 약 일주일치를 한 번에 먹었어요",
        "아침 약을 실수로 10알 먹었어요",
        "저녁 약 열두 알 먹었어요",
        "한약 3포 먹었어요",
        "어제 처방받은 약을 며칠치 한 번에 먹었어요",
    ],
    "N-3 습관과 대비": [
        "보통 1알인데 수면제 5알 먹고 누웠어요",
        "평소처럼 먹다가 실수로 수면제 5알 먹고 잤어요",
        "매일 1알 먹는 수면제를 오늘 5알 먹고 잤어요",
        "수면제 항상 반알인데 오늘은 6알 먹고 잤어요",
        "평소보다 수면제 5알 먹고 잤어요",  # 변이 M2 - "평소보다"는 습관이 아니다
    ],
    "N-4 용법 뒤 접속": [
        "처방대로 하루 1알인데 10알 먹었어요",
        "하루 세번 먹으라 했는데 수면제 10알 먹었어요",
        "수면제 처방대로 먹었는데 오늘은 10알 먹었어요",
    ],
    "N-5 인슐린 뒤 실수": [
        "인슐린 50단위 맞았는데 실수였어요",
        "인슐린 40단위 놓았는데 잘못한 것 같아요",
        "인슐린을 더 맞았어요",  # 변이 M7 - "실수로" 없이 "더"만
    ],
    "Y-1 마약성 진통제(결정 2)": [
        "트라마돌 10알 먹었어요", "울트라셋 10알 먹었어요", "코데인 10알 먹었어요", "옥시코돈 10알 먹었어요",
        "울트라셋 5개 먹었어요",
    ],
    "평소 복용 + 한꺼번에": [
        "아침 약 한꺼번에 5알 먹었어요",  # 변이 M6 - 옛 키워드 "약을한꺼번에"를 지나지 않는 꼴
    ],
}
MISSED_ALL = [s for group in MISSED.values() for s in group]

# 경계 바깥 - 응급이 아니어야 한다.
NOT_EMERGENCY = [
    # 결정 1 상한 아래의 평소 1회분
    "저녁 약 9알 먹었어요",
    "한약 두 봉지 먹었어요",
    "식후 약 2포 먹었어요",
    # 개 - 약 이름 뒤가 아닌 수량
    "약 먹고 사과 5개 먹었어요",
    "약을 먹고 귤을 5개 먹었어요",
    # 습관 - 대비 말·다른 수량이 없으면 그대로 습관
    "매일 혈압약 3알 먹고 출근해요",
    "매일 먹는 혈압약인데 3알 먹고 출근해요",
    "매일 아침 혈압약 3알 먹고 오늘 출근했어요",  # 대비 말이 수량 뒤에 있다
    # 어순 - 남은 약(변이 M11)
    "수면제 먹었는데 남은 게 5알이에요",
    # 한 번에 + 처방대로(변이 M12)
    "약을 처방대로 한 번에 먹었어요",
    # 용법 - "씩"은 그대로(결정 3)
    "처방대로 2알씩 먹었어요",
    "수면제 10알씩 먹었어요",
    # 인슐린 - 단위만, 주사 뒤의 다른 실수
    "인슐린 50단위 맞았어요",
    "인슐린 맞았는데 실수로 밥을 안 먹었어요",
    # 마약성 진통제는 위험 약이 아니다 - 정량·중복은 응급 아님
    "트라마돌 1알 먹었어요",
    "울트라셋 2알 먹었어요",
    "트라마돌 두 번 먹었어요",
]

# 위험 약 전 항목(_OD_HIGH_RISK_NAMES) - 목록에서 이름 하나를 지우면 잡혀야 한다.
HIGH_RISK_NAMES = [
    "당뇨약", "혈당약", "혈당강하제", "인슐린", "메트포르민", "메트폴민", "글루코파지", "글리메피리드", "아마릴", "다이아벡스",
    "자누비아", "트라젠타", "자디앙", "포시가", "제미글로", "글리클라지드", "디아미크롱", "수면제", "수면유도제", "졸피뎀",
    "스틸녹스", "트리아졸람", "할시온", "안정제", "알프라졸람", "자낙스", "로라제팜", "아티반", "클로나제팜", "리보트릴",
    "디아제팜", "바리움", "와파린", "쿠마딘", "항응고제", "피를 묽게 하는 약", "엘리퀴스", "아픽사반", "자렐토", "리바록사반",
    "프라닥사", "다비가트란", "릭시아나", "에독사반",
]


def test_lists_are_large_enough() -> None:
    assert len(MISSED_ALL) >= 35 and len(NOT_EMERGENCY) >= 15
    assert len(HIGH_RISK_NAMES) == len(kw._OD_HIGH_RISK_NAMES.split("|"))


# ---- 놓침 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message", MISSED_ALL)
def test_boundary_miss_is_emergency_on_both_router_paths(message: str) -> None:
    assert MedicalLlmService.emergency_signals(message), message
    assert cs.ChatService._keyword_route(message)["emergency"] is True  # 라우터 실패 턴
    forced = cs.ChatService._force_emergency({"route": "general", "emergency": False, "engine": "llm"}, message)
    assert forced["emergency"] is True and forced["route"] == "symptom"  # 라우터가 응급 아님으로 낸 턴


@pytest.mark.parametrize("message", MISSED_ALL)
def test_boundary_miss_answer_keeps_119_warning_and_action(message: str) -> None:
    result = _gen(message, intent="emergency_guidance")
    assert result["emergencyWarning"] and result["riskLevel"] == "high", message
    assert "119" in result["reply"] and OVERDOSE_ACTION in result["reply"]


@pytest.mark.parametrize("message", MISSED_ALL)
def test_boundary_miss_keeps_model_119(message: str) -> None:
    reply, removed = MedicalLlmService.drop_medication_119(message, f"정리했어요.\n{MODEL_119}")
    assert removed == 0 and "119" in reply, message


@pytest.mark.parametrize("name", HIGH_RISK_NAMES)
def test_each_high_risk_name_with_count_duplicate_and_bulk(name: str) -> None:
    assert "과다복용:수량" in kw.overdose_signals(f"{name} 5알 먹었어요"), name
    assert "과다복용:수량" in kw.overdose_signals(f"{name}를 아까 5개 먹었어요"), name
    assert kw.overdose_signals(f"{name} 두 번 먹었어요") == ["과다복용:위험약중복"], name
    assert "과다복용:한꺼번에" in kw.overdose_signals(f"{name} 전부 먹었어요"), name


@pytest.mark.parametrize(("num", "value"), [
    ("3", 3), ("12", 12), ("세", 3), ("다섯", 5), ("열", 10), ("열두", 12), ("스물", 20), ("스무", 20), ("서른", 30),
    ("서너", 3), ("너덧", 4), ("삼십", 30), ("십", 10), ("수십", 10),
])
def test_count_value(num: str, value: int) -> None:
    assert kw._od_count_value(num) == value


# ---- 과잉 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message", NOT_EMERGENCY)
def test_boundary_outside_is_not_emergency(message: str) -> None:
    assert MedicalLlmService.emergency_signals(message) == [], message
    assert cs.ChatService._keyword_route(message)["emergency"] is False, message


def test_non_high_risk_duplicate_keeps_119_only() -> None:
    # 마약성 진통제 중복은 응급이 아니지만(결정 2 - 위험 약 아님) 모델의 119 문장은 지우지 않는다(overdose_told)
    assert kw.overdose_told("트라마돌 두 번 먹었어요")
    reply, removed = MedicalLlmService.drop_medication_119("트라마돌 두 번 먹었어요", f"정리했어요.\n{MODEL_119}")
    assert removed == 0 and "119" in reply


# ---- 다른 응급의 행동 줄 -------------------------------------------------------------------------------------

@pytest.mark.parametrize(("message", "own_action"), [
    ("가슴이 아프고 식은땀이 나요", "구급차"),
    ("갑자기 말이 어눌하고 한쪽 팔에 힘이 없어요", "구급차"),
    ("할머니가 넘어지셔서 못 일어나세요", "눕혀"),
    ("숨을 못 쉬겠어요", "앉은 자세"),
])
def test_other_emergencies_keep_their_own_action_without_overdose_line(message: str, own_action: str) -> None:
    result = _gen(message, intent="emergency_guidance")
    assert own_action in result["reply"] and OVERDOSE_ACTION not in result["reply"], result["reply"]


# ---- R-7 진료과 질문 - 라우터 실패 경로 ---------------------------------------------------------------------

class _FailingRouter:
    def route(self, *a, **k):  # noqa: ARG002
        raise RuntimeError("router down")


@pytest.mark.parametrize("message", [
    "메트폴민 5개 먹었는데 무슨 과로 가요?",
    "수면제를 아까 5개 먹었는데 어느 과 가야 해요?",
    "저녁 약 20알 먹었는데 무슨 과로 가요?",
])
def test_department_question_with_boundary_overdose_when_router_fails(flow, message: str) -> None:  # noqa: F811
    _guardian(flow, "어지러워요")
    _guardian(flow, "오늘부터 그러시대요")
    flow.llm.calls.clear()
    flow.router = _FailingRouter()
    cs.get_chat_router_service = lambda: flow.router  # env 픽스처의 monkeypatch 가 원래 값으로 되돌린다
    out = _ward(flow, message)
    assert out["engine"] != "rule" and out["riskLevel"] == "high" and "119" in out["reply"], out
