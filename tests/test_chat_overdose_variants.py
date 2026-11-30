"""과다 복용 응급 판정 보강(2026-11-30, H-1 기능 점검 FAIL - BE docs/(2026-11-29) audit-ai-overdose-emergency.md R-1~R-7·A-1·M-1·M-2).

#366은 감사 재현 문장만 고쳐, 흔한 변형("수면제 5개"·"5알 먹고"·"한 통"·리보트릴·"당뇨약 2번"·용법 낱말이 섞인 문장)에서
119 문장이 지워지고 경고 박스가 없었다. 진료과 질문을 붙이면 응급 판정보다 진료과 고정 답이 먼저 나갔다(R-7).
사용자 결정(2026-11-30): ① 한 통·전부·다·모두·한 줌은 위험 약과 함께일 때만 ② "아침 약 N알"·"약 한 봉지"는 위험 약 이름이나
"한꺼번에"가 없으면 응급이 아니다 ③ 약 이름에 위험 약 성분·상품명과 흔한 진통제 성분을 넣는다.
모델·유료 API는 부르지 않는다(가짜 로더·가짜 라우터).
"""
from __future__ import annotations

import time

import pytest

from app.services import chat_keywords as kw
from app.services import chat_service as cs
from app.services.medical_llm_service import MedicalLlmService
from tests.test_chat_carer_legacy_and_dept_info import _guardian, _ward, flow  # noqa: F401
from tests.test_chat_followup_question import env  # noqa: F401
from tests.test_chat_overdose_emergency import MODEL_119, OVERDOSE_ACTION, _gen

# 점검 표 놓침(R-1~R-6·A-1) - 응급이어야 한다.
MISSED = {
    "R-1 개": [
        "수면제 5개 먹었는데 괜찮나요",
        "수면제 다섯 개 먹었는데 괜찮나요",
        "졸피뎀 10mg 5개 먹었는데 괜찮나요",
    ],
    "R-2 말 꼴·어순": [
        "수면제 5알 먹고 누웠는데 괜찮나요",
        "수면제 5알 먹음",
        "수면제 5알 복용함",
        "엄마가 수면제 5알 드셔서 걱정돼요",
        "아버지가 수면제 5알 잡수셨어요",
        "수면제 5알 넘겼어요",
        "수면제 먹었는데 5알이에요",
        "수면제 5알. 먹었는데 괜찮나요",
        "진통제 7알 먹어서 속이 쓰려요",
    ],
    "R-3 한 통·전부(위험 약)": [
        "수면제 한 통 먹었어요",
        "수면제 전부 먹었어요",
        "수면제 다 먹었어요",
        "수면제 모두 먹어버렸어요",
        "수면제 한 줌 먹었어요",
        "아버지가 당뇨약을 많이 드셨어요",
        "안정제를 잔뜩 먹었어요",
        "어머니가 약통에 있던 약을 통째로 드셨어요",
    ],
    "R-4 약 이름": [
        "리보트릴 10알 먹었어요", "클로나제팜 10알 먹었어요", "디아제팜 10알 먹었어요", "할시온 10알 먹었어요",
        "트리아졸람 10알 먹었어요", "아픽사반 10알 먹었어요", "리바록사반 10알 먹었어요", "자디앙 10알 먹었어요",
        "글루코파지 10알 먹었어요", "메트폴민 10알 먹었어요", "아세트아미노펜 10알 먹었어요", "이부프로펜 10알 먹었어요",
        "부루펜 10알 먹었어요", "애드빌 10알 먹었어요", "플라빅스 10알 먹었어요", "디곡신 10알 먹었어요",
        "자렐토 두 번 먹었어요", "리보트릴 또 먹었어요",
    ],
    "R-5 2번·다시·투여": [
        "당뇨약 2번 먹었어요",
        "인슐린 2번 맞았어요",
        "당뇨약 2번 복용했어요",
        "당뇨약 다시 먹었어요",
        "인슐린 두번 투여했어요",
        "인슐린을 실수로 더 맞았어요",
        "인슐린 50단위를 잘못 맞았어요",
    ],
    "R-6 용법 낱말 속 과다": [
        "하루 세 번 먹는 당뇨약을 한 번에 10알 먹었어요",
        "처방대로 안 먹고 수면제 10알 먹었어요",
        "수면제 10알씩이나 먹었어요",
        "하루 세 번 먹는 당뇨약을 10알 먹었어요",
    ],
    "A-1 수 표현·낱말": [
        "수면제 서너 알 먹었어요",
        "수면제 너덧 알 먹었어요",
        "수면제 열두 알 먹었어요",
        "수면제 스물 알 먹었어요",
        "수면제 삼십 알 먹었어요",
        "수면제 ５알 먹었어요",
        "수면제를 과량 복용했어요",
        "진통제를 과복용했어요",
    ],
}
MISSED_ALL = [s for group in MISSED.values() for s in group]

# 점검 표 과잉(M-1, 결정 2)과 이번에 넓힌 꼴의 경계 - 응급이 아니어야 한다.
NOT_EMERGENCY = [
    # M-1 평소 1회분(이름 없는 약 + 평소 복용 문맥)
    "아침 약 5알 먹었어요",
    "처방받은 약 5알을 아침에 먹었어요",
    "병원에서 준 약 4알 먹었어요",
    "한약 2포 먹었어요",  # 3포 이상은 1회분으로 보지 않는다(2026-12-01 결정 1 - test_chat_overdose_boundary)
    "약 한 봉지를 다 드셨어",
    "아침약은 한 번에 먹었어요",
    "알약을 통째로 삼켰는데 괜찮나요",
    "저녁 약 6알 드셨어요",
    # 결정 1 - 위험 약이 아니면 한 통·다는 아니다
    "감기약 다 먹었어요, 더 받아야 하나요",
    "혈압약 다 먹었어요",
    "소화제를 전부 먹었어요",
    # 개 - 약 이름 바로 뒤가 아니면 아니다
    "약 먹고 사과 5개 먹었어요",
    # 먹고 - 지금 먹는 용법·바람
    "혈압약 3알 먹고 있어요",
    "어머니가 당뇨약 3알 드시고 계세요",
    "수면제 3알 먹고 싶어요",
    "매일 혈압약 3알 먹고 출근해요",
    # 한꺼번에 + 먹고 = 매일 하는 일(시험지 h4.M03) - 한꺼번에·중복 꼴은 지난 일 꼴만 본다
    "아침에 갑상선약이랑 칼슘제를 한꺼번에 먹고 바로 커피 마시는데 괜찮은거죠?",
    "당뇨약 먹고 또 어지러워요",
    # 어순 - 남은·받은 약
    "수면제 먹고 남은 게 5알이에요",
    # 용법이 그 수량을 말함
    "처방대로 수면제 3알 먹었어요",
    "당뇨약 2알씩 먹었어요",
    "하루 세 번 3알 먹었어요",
    "수면제 3알을 처방대로 먹었어요",
    # 2번 - 용법·덜 먹음
    "하루 3번 먹는 약을 2번만 먹었어요",
    "당뇨약 하루 2번 먹었어요",
    # 인슐린 단위만 - 평소 양은 사람마다 다르다(계획 ⑤)
    "인슐린 50단위 맞았어요",
    "인슐린 20단위 맞았는데 밥을 언제 먹어요",
    # 낱말 - 앞으로의 일·정보 질문
    "수면제 치사량이 얼마예요",
    "과복용하면 어떻게 돼요",
    "수면제 서너 알 먹어도 되나요",
]

# 위험 약 각 항목(변이 대상: 목록에서 이름 하나를 지우면 잡혀야 한다).
HIGH_RISK_NAMES = [
    "당뇨약", "혈당약", "인슐린", "메트포르민", "메트폴민", "글루코파지", "아마릴", "자누비아", "자디앙", "포시가",
    "수면제", "졸피뎀", "스틸녹스", "할시온", "안정제", "자낙스", "아티반", "리보트릴", "디아제팜",
    "와파린", "항응고제", "엘리퀴스", "아픽사반", "자렐토", "리바록사반", "프라닥사", "릭시아나",
]


def test_lists_are_large_enough() -> None:
    assert len(MISSED_ALL) >= 20 and len(NOT_EMERGENCY) >= 20


# ---- 놓침 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message", MISSED_ALL)
def test_missed_variant_is_emergency(message: str) -> None:
    assert MedicalLlmService.emergency_signals(message), message
    assert cs.ChatService._keyword_route(message)["emergency"] is True  # 라우터 실패 턴
    forced = cs.ChatService._force_emergency({"route": "general", "emergency": False, "engine": "llm"}, message)
    assert forced["emergency"] is True and forced["route"] == "symptom"  # 라우터가 응급 아님으로 낸 턴


@pytest.mark.parametrize("message", MISSED_ALL)
def test_missed_variant_answer_keeps_119_warning_and_action(message: str) -> None:
    forced = cs.ChatService._force_emergency({"route": "symptom", "emergency": False}, message)
    result = _gen(message, intent="emergency_guidance" if forced["emergency"] else "medical_advice")
    assert result["emergencyWarning"] and result["riskLevel"] == "high", message
    assert "119" in result["reply"] and OVERDOSE_ACTION in result["reply"]


@pytest.mark.parametrize("message", MISSED_ALL)
def test_missed_variant_keeps_model_119(message: str) -> None:
    reply, removed = MedicalLlmService.drop_medication_119(message, f"정리했어요.\n{MODEL_119}")
    assert removed == 0 and "119" in reply


@pytest.mark.parametrize("name", HIGH_RISK_NAMES)
def test_each_high_risk_name_makes_duplicate_and_bulk_emergency(name: str) -> None:
    assert kw.overdose_signals(f"{name} 두 번 먹었어요") == ["과다복용:위험약중복"], name
    assert "과다복용:한꺼번에" in kw.overdose_signals(f"{name} 전부 먹었어요"), name


@pytest.mark.parametrize("message", ["엄마가 약을 몽땅 드셨어요", "약을 한 주먹 먹었어요", "감기약 한 봉지를 다 털어 넣었어요"])
def test_existing_bulk_words_stay_for_any_drug(message: str) -> None:
    # 지금 잡던 꼴(몽땅·한 주먹·다 털어)은 위험 약이 아니어도 그대로 응급이다
    assert "과다복용:한꺼번에" in kw.overdose_signals(message)


@pytest.mark.parametrize(("message", "hit"), [
    ("진통제 하루 최대 3알인데 4알 먹었어요", True),
    ("진통제 하루 최대 3알인데 3알 먹었어요", False),  # 최대와 같으면 초과가 아니다
])
def test_max_number_boundary(message: str, hit: bool) -> None:
    assert ("과다복용:최대초과" in kw.overdose_signals(message)) is hit


@pytest.mark.parametrize(("message", "hit"), [
    ("수면제 3알 먹었어요", True),
    ("수면제 2알 먹었어요", False),  # 수량 기준 3(2026-11-28 결정)
    ("수면제 열한 알 먹었어요", True),
])
def test_count_threshold(message: str, hit: bool) -> None:
    assert bool(kw.overdose_signals(message)) is hit


# ---- 과잉 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("message", NOT_EMERGENCY)
def test_routine_and_boundary_sentences_are_not_emergency(message: str) -> None:
    assert MedicalLlmService.emergency_signals(message) == [], message
    assert MedicalLlmService.classify_intent(message) != "emergency_guidance"


@pytest.mark.parametrize("message", ["아침 약을 한꺼번에 5알 먹었어요", "아침에 수면제 5알 먹었어요", "저녁에 타이레놀 10알 먹었어요"])
def test_routine_context_does_not_hide_named_drug_or_all_at_once(message: str) -> None:
    # 결정 2의 제외는 이름 없는 약에만 - 위험 약·이름 있는 약·"한꺼번에"는 그대로 응급
    assert MedicalLlmService.emergency_signals(message), message


@pytest.mark.parametrize("message", ["가슴이 너무 아프고 식은땀이 나요", "할머니가 넘어지셔서 못 일어나세요", "숨을 못 쉬겠어요"])
def test_other_emergencies_get_no_overdose_action(message: str) -> None:
    result = _gen(message, intent="emergency_guidance")
    assert OVERDOSE_ACTION not in result["reply"]


# ---- R-7 진료과 질문(process_message 경로) -------------------------------------------------------------------

class _FailingRouter:
    def route(self, *a, **k):  # noqa: ARG002
        raise RuntimeError("router down")


def _prime(flow) -> None:  # noqa: F811
    # 앞 답에 진료과(신경과)가 있는 대화 - 진료과 고정 답이 나갈 수 있는 상태
    _guardian(flow, "어지러워요")
    _guardian(flow, "오늘부터 그러시대요")
    flow.llm.calls.clear()


@pytest.mark.parametrize("message", ["수면제 5알 먹었는데 무슨 과로 가요?", "당뇨약 2번 먹었는데 어느 과 가야 해요?"])
def test_department_question_with_overdose_goes_emergency(flow, message: str) -> None:  # noqa: F811
    _prime(flow)
    flow.router.emergency = False  # 라우터가 응급 아님으로 낸 턴
    out = _guardian(flow, message)
    assert out["engine"] != "rule" and not out["reply"].endswith("찾아드릴까요?")
    assert out["riskLevel"] == "high" and "119" in out["reply"]
    assert flow.llm.calls and flow.llm.calls[-1]["intent"] == "emergency_guidance"


def test_department_question_with_overdose_when_router_fails(flow) -> None:  # noqa: F811
    _prime(flow)
    flow.router = _FailingRouter()
    cs.get_chat_router_service = lambda: flow.router  # env 픽스처의 monkeypatch 가 원래 값으로 되돌린다
    out = _ward(flow, "수면제 5알 먹었는데 무슨 과로 가요?")
    assert out["riskLevel"] == "high" and "119" in out["reply"]


def test_plain_department_question_keeps_fixed_answer(flow) -> None:  # noqa: F811
    _prime(flow)
    out = _guardian(flow, "무슨 과 가야 해요?")
    assert out["engine"] == "rule" and out["reply"].endswith("찾아드릴까요?")


# ---- 성능 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("filler", ["약", "수면제 5", "먹었는데 ", "하루 세 번 ", "아"])
def test_long_input_stays_fast(filler: str) -> None:
    text = (filler * (40000 // len(filler)))[:40000]
    started = time.perf_counter()
    kw.overdose_signals(text)
    kw.overdose_told(text)
    assert time.perf_counter() - started < 0.5
