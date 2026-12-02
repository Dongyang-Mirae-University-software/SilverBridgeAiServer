"""2026-12-01 AI #371 후속 - 갑자기 생긴 마비 등 뇌졸중 의심 문장 응급 판정, 손목·발목을 목(이비인후과·기침 경고)으로 보지 않기.

사용자 결정(2026-12-01): 마비는 "균형" 기준, 추가 징후는 얼굴·입 처짐·한쪽 눈·겹쳐 보임·한 손·팔 힘·감각(어지럼 + 못 걸음은 아님),
"갑자기" 갈래(실어·한쪽 팔다리 힘 빠짐·머리 비유 통증)는 라우터 성공 경로에도, 목은 손목·발목만.
"""
from __future__ import annotations

import pytest

from app.services import chat_keywords as ck
from app.services.chat_service import ChatService
from app.services.medical_llm_service import MedicalLlmService as M


def _router_ok_emergency(message: str) -> bool:
    """라우터가 비응급(symptom)이라고 답한 턴 - 키워드 보강(_force_emergency)만으로 응급이 되는가."""
    route = {"route": "symptom", "emergency": False, "symptom_summary": message}
    return bool(ChatService._force_emergency(route, message).get("emergency"))


def _router_fail_emergency(message: str) -> bool:
    return bool(ChatService._keyword_route(message)["emergency"])


def _rules(message: str) -> list[str]:
    return [name for name, _ in M.drug_direct_sentences(message, "")]


# ---- 놓침 → 응급(라우터 성공·실패 두 경로, 119 행동 줄) -------------------------------------------------------------------

STROKE_MISSES = [
    "갑자기 마비가 왔어요",
    "마비가 오고 말이 잘 안 나와요",
    "얼굴 한쪽이 마비된 것 같아요",
    "방금 팔이 마비됐어요",
    "갑자기 한쪽 팔다리가 안 움직여요",
    "갑자기 말이 어눌해졌어요",
    "갑자기 앞이 안 보여요",
    "갑자기 머리가 깨질 듯 아파요",
    "엄마가 갑자기 한쪽 입이 처졌어요",
    # 결정 2 추가 징후
    "갑자기 한쪽 눈이 안 보여요",
    "갑자기 물건이 두 개로 보여요",
    "갑자기 오른손에 힘이 없어요",
    "갑자기 팔에 감각이 없어요",
    "입꼬리가 한쪽으로 처졌어요",
    "얼굴이 갑자기 비뚤어졌어요",
    "자고 일어나니 입이 한쪽으로 돌아갔어요",
    # 결정 3 "갑자기" 갈래
    "엄마가 갑자기 말을 못 하고 멍하니 계세요",
    "갑자기 오른쪽 팔에 힘이 빠졌어요",
    # 만성 문맥이 있어도 "갑자기·방금"이면 응급, 발생 꼴 "마비가 오고"
    "후유증이 있는데 갑자기 다시 마비가 왔어요",
    "3시간 전부터 갑자기 한쪽 팔이 마비됐어요",
    "마비가 오고 무릎이 아파요 어떻게 해요?",
    "팔베개하고 잤더니 한쪽 팔이 마비됐어요",
]


@pytest.mark.parametrize("message", STROKE_MISSES)
def test_stroke_sign_is_emergency_on_both_paths(message) -> None:
    assert ck.emergency_signals(message)
    assert _router_ok_emergency(message)
    assert _router_fail_emergency(message)
    assert "chest_stroke" in [name for name, _ in M.emergency_action_sentences(message)]


@pytest.mark.parametrize(
    ("message", "signal"),
    [
        ("갑자기 마비가 왔어요", "뇌졸중:마비"),
        ("방금 팔이 마비됐어요", "뇌졸중:마비"),
        ("엄마가 갑자기 한쪽 입이 처졌어요", "뇌졸중:얼굴처짐"),
        ("갑자기 한쪽 눈이 안 보여요", "뇌졸중:시야"),
        ("갑자기 물건이 두 개로 보여요", "뇌졸중:겹쳐보임"),
        ("갑자기 오른손에 힘이 없어요", "뇌졸중:손팔"),
        ("엄마가 갑자기 말을 못 하고 멍하니 계세요", "뇌졸중:실어"),
        ("갑자기 오른쪽 팔에 힘이 빠졌어요", "뇌졸중:한쪽"),
        ("갑자기 머리가 깨질 듯 아파요", "뇌출혈:두통"),
        ("갑자기 다리에 마비 증상이 있어요", "뇌졸중:마비"),  # 시작 낱말만(발생 꼴·한쪽 없음)
        ("왼쪽 다리에 마비 증상이 있어요", "뇌졸중:마비"),  # 한쪽만(시작 낱말·발생 꼴 없음)
    ],
)
def test_stroke_signal_names(message, signal) -> None:
    assert signal in ck.stroke_signals(message)


# ---- 과잉 → 응급 아님 -------------------------------------------------------------------------------------------------

NOT_EMERGENCY = [
    "다리가 저려요",
    "심장마비로 돌아가셨어요",
    "소아마비를 앓았어요",
    # 2026-12-02 사용자 결정으로 응급으로 옮김: "운동하고 나서 갑자기 팔에 힘이 없어요"(R-6 "갑자기"가 활동 문맥보다 우선),
    #   "갑자기 어지럽고 똑바로 못 걷겠어요"(균형 상실) - tests/test_medical_stroke_exclusion_scope.py
    "갑자기 눈이 가려워요",
    "입원했는데 다리가 처져요",
    "갑자기 손자가 힘이 없어요",
    "갑자기 기운이 축 처졌어요",
    # 아래는 시작 낱말이 있어 예외 한 갈래만으로 빠지는 문장(변이 확인용)
    "갑자기 식은땀이 나고 눈앞이 캄캄해요",  # 실신 전조 - 라우터 실패 경로(실신전조 패턴)에서만 응급, 위기 해제 판정 유지
]


@pytest.mark.parametrize("message", NOT_EMERGENCY)
def test_not_stroke_emergency(message) -> None:
    assert ck.stroke_signals(message) == []
    assert not _router_ok_emergency(message)


def test_numbness_keeps_stroke_sign_line_without_emergency() -> None:
    assert "numbness_stroke_sign" in _rules("손이 저리고 마비되는 느낌이 가끔 있어요")


def test_router_fail_only_patterns_unchanged() -> None:
    # "갑자기"가 없는 갈래는 지금처럼 라우터 실패 경로에서만(결정 3).
    message = "평생 이런 두통은 처음이에요"
    assert "뇌출혈:두통" in ck.fallback_emergency_signals(message)
    assert ck.stroke_signals(message) == []
    message = "오른팔이랑 오른쪽 다리에 힘이 빠졌어요"
    assert "뇌졸중:한쪽" in ck.fallback_emergency_signals(message)
    assert "뇌졸중:한쪽" not in ck.stroke_signals(message)


def test_overdose_signals_unchanged_by_stroke_rule() -> None:
    assert ck.overdose_signals("갑자기 마비가 왔어요") == []
    assert ck.overdose_signals("수면제 5알 먹었는데 괜찮나요?")


def test_long_input_is_fast() -> None:
    import time

    text = ("갑자기 마비가 " * 2000 + "한쪽 입이 처지고 " * 2000 + "갑자기 눈 앞 " * 2000)[:40000]
    start = time.perf_counter()
    ck.emergency_signals(text)
    M.emergency_action_sentences(text)
    assert time.perf_counter() - start < 2.0


# 2026-12-02 사용자 결정 "빼기 없애고 넓게 잡기"(BE docs/(2026-12-02) fix-ai-stroke-broad.md): 응급을 지우던 빼기(정보 질문·가정·걱정·
# 부정·만성·치과·마취·자세·노화·안경·감정·아이·동물·아픔)를 세 층 모두에서 없앴다. 아래 문장의 119는 안전한 쪽의 과잉으로 수용하고
# 두 경로가 같게 응급인지만 고정한다.
NOT_EMERGENCY_NOW_BROAD = [
    "예전부터 다리에 마비가 있어요",
    "안면마비 치료 중인데 침 맞아도 돼요?",
    "손이 저리고 마비되는 느낌이 가끔 있어요",
    "마취가 덜 풀려서 입이 마비된 것 같아요",
    "오래 앉아 있었더니 다리가 마비된 것 같아요",
    "팔베개하고 잤더니 팔이 마비된 것 같아요",
    "마비가 올까봐 걱정돼요",
    "뇌졸중이 오면 마비가 오나요?",
    "마비는 없어요",
    "뇌졸중 마비 예방하려면 뭘 해야 해요?",
    "나이 들어서 얼굴이 처졌어요",
    "방금 안경을 벗었더니 눈이 잘 안 보여요",
    "목이 쉬어서 갑자기 말을 못 하겠어요",
    "갑자기 넘어졌는데 마비는 없어요",
    "갑자기 마비가 오면 어떻게 해야 해요?",
    "갑자기 오는 마비를 예방하려면 뭘 해요?",
    "갑자기 눈이 안 보일까봐 걱정이에요",
    "보톡스 맞고 나서 한쪽 입꼬리가 처졌어요",
]


@pytest.mark.parametrize("message", NOT_EMERGENCY_NOW_BROAD)
def test_medical_stroke_palsy_accepted_broad(message) -> None:
    assert _router_ok_emergency(message) and _router_fail_emergency(message), message
