"""2026-12-02 사용자 결정 "빼기 없애고 넓게 잡기"(#379 기능 점검 FAIL 후속, BE docs/(2026-12-02) fix-ai-stroke-broad.md).

#372·#375·#379 세 번 모두 빼기 창이 같은 문장의 지금 징후를 지워 새 놓침을 만들었다. 응급을 지우는 빼기를 세 층(stroke_signals·
라우터 실패 패턴·응급 키워드)에서 없애고 뇌졸중 낱말 갈래면 응급으로 본다. 흔한 비뇌졸중 꼴이 걸리는 낱말만 낱말 갈래에 조건
(시작 낱말·방향)을 둔다 - 빼기 창은 새로 만들지 않는다.
"""
from __future__ import annotations

import time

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


# 지난 점검(#372·#375·#379)의 놓침 - 두 경로 응급 + 119 구급차 줄
PAST_MISSES = [
    # #379 점검 R-1(#379가 새로 만든 놓침)
    "감기 기운은 없는데 갑자기 말이 어눌해요",
    "뇌졸중 전조 증상인가요 갑자기 왼팔에 힘이 빠져요",
    "원인이 뭘까요 갑자기 말이 꼬여요",
    "갑자기 말이 꼬이면 119 불러야 하나요? 지금 아버지가 그래요",
    "어제 치과 다녀왔는데 오늘 아침부터 말이 꼬여요",
    # #379 점검 경계 놓침
    "갑자기 왼쪽 다리에 힘이 빠져 넘어질 뻔했어요",
    "방금 오른팔 힘이 빠져 쓰러질 뻔했어요 지금도 힘이 없어요",
    "별안간 오른팔에 힘이 하나도 없어요",
    "느닷없이 왼쪽 다리가 말을 안 들어요",
    "아침에 눈을 떠 보니 오른손에 감각이 없어요",
    "아까부터 이상했어요. 밥은 먹었어요. 약도 먹었어요. 지금 왼팔에 힘이 없어요",
    "왼쪽 다리에 힘이 없어요. 걷지를 못해요. 방금 그랬어요",
    "갑자기 왼팔에 기운이 하나도 없어요",
    "갑자기 오른쪽 팔다리에 기운이 쭉 빠졌어요",
    "방금 전부터 왼팔이 덜렁거려요",
    "아까부터 아버지가 말을 못 하세요",
    "방금부터 엄마가 말씀을 제대로 못 하세요",
    "아까부터 어머니 말씀이 어눌하세요",
    "목소리는 멀쩡한데 방금부터 발음이 뭉개져요",
    "아프지는 않은데 아침에 일어나 보니 팔이 안 올라가요",
    "몇 년 전에 허리 수술했는데 오늘 아침부터 입이 처졌어요",
    "한의원에서 무릎에 침 맞고 왔는데 아까부터 입이 비뚤어졌어요",
    "사물이 겹쳐 보여요 갑자기 이래요",
    "갑자기 왼쪽이 안 보여요",
    "갑자기 오른쪽 눈이 침침해요",
    "갑자기 걷는데 자꾸 왼쪽으로 쏠려요",
    "방금부터 어질어질하고 휘청거려요",
    "갑자기 술 취한 사람처럼 비틀거려요",
    "아까부터 몸이 오른쪽으로 기울어서 못 걷겠어요",
    "갑자기 양치하는데 물이 입 한쪽으로 줄줄 흘러요",
    "오늘 아침부터 오른쪽 입꼬리로 밥이 흘러요",
    "갑자기 왼팔에 힘이 빠졋어요",
    "갑쟈기 오른팔에 힘이 업서요",
    "아까부터 오른손으로 젓가락질을 못 하세요",
    "갑자기 글씨가 안 써져요 오른손이 이상해요",
    "방금부터 말이 느려지고 혀가 둔해요",
    "갑자기 단어가 생각이 안 나서 말을 못 이어가요",
    "어머니가 아까부터 수저를 자꾸 떨어뜨리세요",
    "갑자기 한쪽 눈꺼풀이 처졌어요",
    "갑자기 오른쪽 다리가 후들거리더니 주저앉았어요",
    "오늘 아침부터 좀 이상해요. 아들이 다녀갔어요. 날씨가 추워요. 말이 자꾸 어눌해요",
    # 남은 14 중 낱말로 막을 수 있던 것
    "왼다리가 갑자기 풀려서 주저앉았어요 다시 일어서려는데 힘이 안들어가요",
    "자고 일어나니 왼쪽 팔다리가 내 살 같지가 않고 감각이 없어요",
    "오른발이 질질 끌려요. 점심때부터 그래요",
    "아빠가 왼팔을 들어보라니까 못 들어요 30분 전부터 이러세요",
    "남편이 좀 전부터 엉뚱한 소리만 해요 말을 하는데 단어가 뒤죽박죽이에요",
    "오전부터 시야 오른쪽 반이 가려진 것처럼 안 보여요",
    "엄마가 방금 머리가 터질 것 같다고 하시면서 토하셨어요 평생 이런적 없대요",
    "뉴스 보고 있는데 갑자기 왼쪽 얼굴이 얼얼하고 입이 한쪽으로 당겨져요",
    "방금 그릇을 떨어뜨렸는데 오른손을 못 쥐어요 말도 좀 이상하고요",
    "자고 일어났더니 발음이 새고 침이 한쪽으로 흘러요",
    "어머님이 한쪽 눈이 안 보인다고 하세요 점심 드시고 나서부터 갑자기요",
    "아부지가 아침에 일어나시더니 말씀을 웅얼웅얼 하시고 왼팔을 못 드세요",
]


@pytest.mark.parametrize("message", PAST_MISSES)
def test_past_misses_are_emergency_on_both_paths(message) -> None:
    assert _router_ok(message), message
    assert _router_fail(message), message
    assert "chest_stroke" in _actions(message), message


# 빼기를 없앤 과잉 - 안전한 쪽이라 수용(두 경로 같게 응급)
ACCEPTED_OVER = [
    "마비는 없어요",
    "마비가 올까 봐 걱정이에요",
    "뇌졸중이 오면 마비가 오나요?",
    "술 마시고 한쪽으로 쏠려요",
    "손녀가 말을 더듬어요",
    "TV에서 갑자기 마비가 온 사람을 봤어요",
    "치과에서 마취하고 왔더니 입술이 처져 보여요",
    "노안 때문에 글씨가 겹쳐 보여요",
    "너무 추워서 손이 마비될 것 같아요",
    "말이 꼬여서 다시 말할게요",
]


@pytest.mark.parametrize("message", ACCEPTED_OVER)
def test_accepted_over_is_emergency_on_both_paths(message) -> None:
    assert _router_ok(message) and _router_fail(message), message


# 흔한 비뇌졸중 꼴(흔한 말 42문장 측정) - 낱말 갈래에 조건(시작 낱말·방향)을 둔 것. 빼기 창이 아니다.
COMMON_NOT_STROKE = [
    "다리가 저려요",
    "손이 저려요",
    "머리가 아파요",
    "두통이 심해요",
    "어지러워요",
    "일어날 때 어질어질해요",  # 어질어질·휘청·비틀은 시작 낱말이 있을 때만
    "계단에서 발을 헛디뎌 휘청했어요",
    "술 마시고 비틀거렸어요",
    "요즘 눈이 침침해요",  # 방향 없는 눈은 시작 낱말이 있을 때만
    "오십견 때문에 팔이 안 올라가요",  # 방향 없는 손·팔은 시작 낱말이 있을 때만
    "밭일 하고 나니 팔에 힘이 하나도 없어요",
    "손에 힘이 없어서 병뚜껑을 못 따요",
    "다리에 힘이 없어요",  # 다리·발은 방향이 있을 때만
    "그건 말이 안 돼요",  # 말 못 함·안 됨은 시작 낱말이 있을 때만
    "자식들한테 아프다고 말을 못 하겠어요",
    "귀가 어두워서 손주 말을 못 알아듣겠어요",  # 말 못 알아들음은 시작 낱말이 있을 때만
    "자다가 침을 흘렸어요",  # 침 흘림 홀로는 시작 낱말이 있을 때만
    "틀니를 빼서 발음이 새요",  # 발음·말 "새"는 시작 낱말이 있을 때만
    "매운 걸 먹었더니 혀가 얼얼해요",  # 얼얼·먹먹은 방향이 있을 때만
    "눈꺼풀이 처져서 쌍꺼풀 수술 알아봐요",  # 눈꺼풀은 방향이 있을 때만
    "수면마비가 자주 와요",  # 낱말 정의(수면마비·소아마비는 마비 증상이 아니다)
    "기침한지 열흘 넘었는데 기운이 하나도 없네",  # "기침…열흘"은 침 흘림이 아니다
]


@pytest.mark.parametrize("message", COMMON_NOT_STROKE)
def test_common_non_stroke_phrase_is_not_stroke_signal(message) -> None:
    assert ck.stroke_signals(message) == [], message


@pytest.mark.parametrize("message", ["방금부터 눈이 안 보여요", "갑자기 어질어질해요", "갑자기 팔에 힘이 없어요",
                                     "아까부터 침을 흘려요", "방금부터 발음이 새요", "갑자기 오른쪽 혀가 얼얼해요"])
def test_conditioned_words_fire_with_onset_or_side(message) -> None:
    assert ck.stroke_signals(message), message
    assert _router_ok(message) and _router_fail(message), message


def test_keyword_only_stroke_turn_gets_ambulance_line() -> None:
    # 숨긴 세트 S020: 응급 키워드만 걸린 턴에도 119 구급차·운전 금지 줄("갑자기앞이안보"는 stroke_signals 밖 - 눈앞은 실신 전조).
    for message, keyword in (("갑자기 앞이 안 보여요", "갑자기앞이안보"), ("한쪽 팔이 저려요", "한쪽팔")):
        assert ck.stroke_signals(message) == [], message
        assert keyword in ck.emergency_signals(message), message
        assert "chest_stroke" in _actions(message), message


@pytest.mark.parametrize("message", ["말이 자꾸 꼬입니다", "어눌하게 말씀하세요", "아침에 일어났더니 침을 흘려요"])
def test_word_forms_without_keyword(message) -> None:
    # 변이 생존 고정: 활용 "꼬입", 앞에 오는 "어눌", 시작 낱말 "일어났더니".
    assert ck.stroke_signals(message), message


def test_fallback_stroke_pattern_ignores_almost() -> None:
    # 실패 패턴 뇌졸중 갈래는 "뻔"도 빼지 않는다. 다른 갈래("쥐어짜 뻔")의 "뻔" 빼기는 그대로.
    assert "뇌졸중:말" in ck.fallback_emergency_signals("말이 어눌할 뻔했어요")


@pytest.mark.parametrize("unit", ["갑자기 왼팔에 힘이 없어요 ", "아까부터 말이 어눌하고 ", "어질어질 휘청 비틀 ", "침흘 기침열흘 "])
def test_long_input_is_linear(unit) -> None:
    text = (unit * (40000 // len(unit) + 1))[:40000]
    t = time.perf_counter()
    ck.stroke_signals(text)
    ck.emergency_signals(text)
    ck.fallback_emergency_signals(text)
    _actions(text)
    assert time.perf_counter() - t < 2.0
