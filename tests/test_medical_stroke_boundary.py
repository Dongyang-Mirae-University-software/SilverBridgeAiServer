"""2026-12-01 AI #372 기능 점검 후속(BE docs/(2026-12-01) audit-ai-medical-chat-stroke-palsy.md) - 뇌졸중 징후 경계.

S-1 한쪽 손 + 저림 결함, S-2 저림이 팔 힘 빠짐을 지움, S-3 시간 낱말·어순, S-4 한쪽 눈 가림, S-5 구어 말 이상·"말을 안 들어요",
P-1 수용성 실어(모든 경로), O-1 정보 질문 "오는 게", O-2 매체·지난 일(다른 사람 이야기는 응급 유지), O-3 한의원, O-4 감정 표현,
O-5 팔목·띄어 쓴 손목. 점검 변이 생존 갈래(M01~M04·M06~M09·M16)도 고정한다.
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


def _rules(message: str) -> list[str]:
    return [name for name, _ in M.drug_direct_sentences(message, "")]


# ---- 점검 PHASE A 문장 - 두 경로 응급 + 119 행동 줄 -----------------------------------------------------------------
EMERGENCY = [
    # 점검에서 놓쳤던 것
    "갑자기 오른손이 저리고 힘이 없어요",  # S-1
    "갑자기 한쪽 손이 저리면서 힘이 빠져요",  # S-1
    "자다가 깨보니 왼손이 저리고 감각이 없어요",  # S-1
    "갑자기 팔에 힘이 빠지고 저려요",  # S-2
    "30분 전부터 왼팔에 힘이 하나도 없어요",  # S-3
    "두 시간 전쯤 오른손에 감각이 없어졌어요",  # S-3
    "왼팔에 힘이 갑자기 빠졌어요",  # S-3 어순
    "오른쪽 팔이 갑자기 힘이 없어요",  # S-3 어순
    "머리가 갑자기 깨질 것 같이 아파요",  # S-3 어순
    "갑자기 오른쪽 눈 앞이 반쯤 가려져요",  # S-4
    "방금 왼쪽 눈이 뿌옇게 흐려졌어요",  # S-4
    "갑자기 한쪽 눈앞이 가려져요",  # S-4 (방향 + 눈앞 + 가려 갈래만)
    "아까부터 혀가 굳어서 말이 잘 안 돼요",  # S-5
    "우리 영감이 아까부터 말을 이상하게 해요 입도 돌아간 거 같고",  # S-5
    "자고 일어나니 왼쪽 팔다리가 말을 안 들어요",  # S-5
    "아까 TV 보다가 갑자기 리모컨을 떨어뜨렸어요. 왼손이 말을 안 들어요",  # S-5 + 앞 문장 시작 낱말
    "엄마가 갑자기 제 말을 못 알아들어요",  # P-1
    "한 시간 전부터 말이 잘 안 나오고 오른팔이 저려요",  # S-3 + S-5
    # 점검에서 잡혔던 것(회귀 방지)
    "갑자기 입이 한쪽으로 비뚤어지고 침을 흘려요",
    "마비 가 왔어요",
    "자다가 깨보니 오른쪽 손에 감각이 없어요",
    "갑자기 얼굴 반쪽이 마비됐어요",
    "엄마가 밥 먹다가 갑자기 숟가락을 떨어뜨리고 팔에 힘이 없대요",
    "3시간 전에 갑자기 왼쪽 얼굴이 처졌는데 지금은 괜찮아요",
    "갑자기 머리가 터질 것처럼 아파요",
    "갑자기 앞이 두개로 겹쳐 보여요",
    "갑작스럽게 한쪽 눈이 안 보이네요",
    "어제는 괜찮았어요. 그런데 오늘 점심 먹고 나서 갑자기 왼손에 힘이 안 들어가요. 혹시 체한 걸까요?",
    "어머니가 아까부터 한쪽 입꼬리가 처져 있어요",
    "방금 전에 아버지 얼굴이 일그러지고 말을 못하셨어요",
    "갑자기 왼쪽이 마비 왔어요",
    "마비가왔다니까요",
    "할아버지가 갑자기 눈이 한쪽만 안 보인대요",
    "1시간 전부터 오른쪽 팔다리가 마비된 거 같아요",
    "방금 오른쪽 손에 힘이 안 들어가서 컵을 떨어뜨렸어요",
    "갑자기 시야 반쪽이 안 보여요",
    "갑자기 사물이 겹쳐 보이고 어지러워요",
    # 다른 사람 이야기는 지금 상황일 수 있어 그대로(O-2 결정)
    "친구 아버지가 갑자기 마비가 왔대요",
    "TV 보다가 갑자기 한쪽 팔에 힘이 빠졌어요",
    "작년에 수술했는데 오늘 갑자기 마비가 왔어요",
    # 점검 변이 생존 갈래 고정
    "자고 일어나니 입이 비뚤어졌어요",  # M01 깨어남 시작 낱말
    "일어나보니 얼굴이 처졌어요",  # M01
    "치과는 다음 주에 가요. 갑자기 입이 처졌어요",  # M02 문장 단위 판정
    "수면마비가 아니라 방금 팔이 마비됐어요",  # M03 대조(아래 비응급과 짝)
    "방금 물건이 겹쳐 보여요",  # M06 "갑자기" 밖 시작 낱말
    "팔이 마비됐어요",  # M07 발생 꼴 "됐"
    "아까부터 시야가 좁아졌어요",  # M08 시야 가려짐 갈래
    "반쪽 몸이 저리고 마비된 것 같아요",  # M09 "반쪽"
]


@pytest.mark.parametrize("message", EMERGENCY)
def test_stroke_boundary_emergency_on_both_paths(message) -> None:
    assert ck.emergency_signals(message), message
    assert _router_ok(message)
    assert _router_fail(message)
    assert "chest_stroke" in _actions(message)


# ---- 점검 PHASE B 문장 - 응급 아님(두 경로) ----------------------------------------------------------------------------
NOT_EMERGENCY = [
    "팔을 베고 잤더니 손이 저리고 감각이 없어요",  # 방향 없는 손·팔 힘 빠짐은 시작 낱말이 있을 때만(2026-12-02 흔한 말 측정)
    # O-2 매체·지난 일 문장 5개는 2026-12-02 사용자 결정("빼기 규칙 걷어내고 보강")으로 아래 ACCEPTED_OVER로 옮겼다.
    "수면마비가 왔어요",  # M03
    "등산하고 와서 다리가 풀려서 힘이 없어요",
    "아까 손녀가 갑자기 말을 안 해서 서운했어요",
]


# 2026-12-02 사용자 결정: 매체·지난 일 빼기를 걷어냈다(문장 전체 빼기가 같은 문장의 지금 징후를 지웠다 - #375 점검 R-1~R-3).
# 이 문장들의 119는 안전한 쪽의 과잉으로 수용하고, 두 경로가 같게 응급인지만 고정한다. R-6("갑자기·방금"이 자세 문맥보다 우선)도 같다.
ACCEPTED_OVER = [
    "TV에서 갑자기 마비가 온 사람을 봤어요",
    "드라마 주인공이 갑자기 얼굴 한쪽이 처지더라고요",
    "갑자기 마비가 왔다는 뉴스를 봤어요",
    "친구 아버지가 작년에 갑자기 마비가 와서 돌아가셨대요",
    "10년 전에 왼쪽 마비가 왔었어요",
    "갑자기 팔에 힘이 없어서 무거운 짐을 못 들겠어요",
    "방금 양반다리로 앉았다 일어났더니 다리가 마비된 것 같아요",
    "방금 손주가 제 팔을 베고 자서 팔에 감각이 없어요",
]


@pytest.mark.parametrize("message", ACCEPTED_OVER)
def test_accepted_over_is_same_on_both_paths(message) -> None:
    assert _router_ok(message) and _router_fail(message), message


@pytest.mark.parametrize("message", NOT_EMERGENCY)
def test_stroke_boundary_not_emergency(message) -> None:
    assert ck.stroke_signals(message) == [], message
    assert not _router_ok(message)
    assert not _router_fail(message)


# 감정 표현·대화 문장은 뇌졸중 신호(이번 규칙)가 아니다. 단 기존 응급 키워드 "말이안나"와 라우터 실패 전용 실어·의식변화 패턴
# (2026-11-06 H-1)은 감정 문맥을 빼지 않아 그대로다(이번 범위 밖 - 키워드 목록은 바꾸지 않았다).
@pytest.mark.parametrize(
    "message",
    [
        "아까 너무 화가 나서 말이 잘 안 나왔어요",
        "갑자기 외국인이 말을 걸었는데 못 알아들었어요",
    ],
)
def test_emotion_or_chat_is_not_stroke_signal(message) -> None:
    # 2026-12-02 넓게 잡기: "갑자기 … 말이 안 나와요"(감정 문맥)는 이제 신호다(아래 _accepted_broad). 시작 낱말이 없는
    #   "말을 못 알아들음"·"말이 잘 안 나왔어요"(과거)는 여전히 아니다.
    assert ck.stroke_signals(message) == [], message


def test_emotion_without_keyword_is_not_emergency_on_router_ok_path() -> None:
    assert not _router_ok("아까 너무 화가 나서 말이 잘 안 나왔어요")


def test_media_word_alone_does_not_block() -> None:
    # "TV 보다가"는 본인 상황 - 매체 제외는 전해 들은 말투·매체 속 인물이 함께일 때만(2026-12-02 #375 점검 R-1, 신호 단위).
    assert "뇌졸중:손팔" in ck.stroke_signals("TV 보다가 갑자기 한쪽 팔에 힘이 빠졌어요")


def test_fainting_prodrome_unchanged() -> None:
    # 방향 낱말 없는 "눈앞이 캄캄"은 실신 전조 - 라우터 실패 경로만(위기 해제 턴 판정 유지).
    for message in ("갑자기 식은땀이 나고 눈앞이 캄캄해요", "갑자기 눈앞이 깜깜해지면서 식은땀이 나요"):
        assert ck.stroke_signals(message) == []
        assert not _router_ok(message)
        assert _router_fail(message)


def test_hand_side_is_read_from_whole_match() -> None:
    # S-1 결함 직접 고정: 방향 낱말이 부위에 붙어 있어도 sided 로 읽혀 저림·자세 문맥에 지워지지 않는다.
    assert "뇌졸중:손팔" in ck.stroke_signals("갑자기 오른손이 저리고 힘이 없어요")
    assert "뇌졸중:손팔" in ck.stroke_signals("갑자기 왼팔을 베고나서 힘이 없어요")
    # 2026-12-02 넓게 잡기: 자세 문맥 빼기를 없앴다 - 방향 없는 손팔 힘 빠짐도 신호다.
    assert "뇌졸중:손팔" in ck.stroke_signals("아까 팔을 베고나서 힘이 없어요")
    assert "뇌졸중:손팔" in ck.stroke_signals("갑자기 팔을 베고나서 힘이 없어요")


# ---- 목 오인식 잔여(O-5) ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("message", ["팔목이 아파요", "손 목이 아파요", "발 목이 시큰거려요", "팔목이 시큰해요"])
def test_wrist_variants_are_not_neck(message) -> None:
    assert ck.symptom_department(message) == "정형외과"
    assert M.answer_department(message) == "정형외과"
    assert "cough_red_flag" not in _rules(message)


@pytest.mark.parametrize("message", ["목이 아파요", "목 아프고 기침해요", "목감기 걸렸어요"])
def test_real_neck_unchanged(message) -> None:
    assert ck.symptom_department(message) == "이비인후과"


def test_long_input_is_fast() -> None:
    text = ("왼팔에 힘이 갑자기 " * 1500 + "아까부터 혀가 " * 1500 + "TV에서 10년 전에 " * 1500)[:40000]
    start = time.perf_counter()
    ck.emergency_signals(text)
    M.emergency_action_sentences(text)
    ck.symptom_department(text)
    assert time.perf_counter() - start < 2.0


# 2026-12-02 사용자 결정 "빼기 없애고 넓게 잡기"(BE docs/(2026-12-02) fix-ai-stroke-broad.md): 응급을 지우던 빼기(정보 질문·가정·걱정·
# 부정·만성·치과·마취·자세·노화·안경·감정·아이·동물·아픔)를 세 층 모두에서 없앴다. 아래 문장의 119는 안전한 쪽의 과잉으로 수용하고
# 두 경로가 같게 응급인지만 고정한다.
NOT_EMERGENCY_NOW_BROAD = [
    "갑자기 마비가 오는 게 뇌졸중인가요?",
    "갑자기 마비가 온다는 게 무슨 뜻이에요?",
    "안면마비 때문에 한의원 다녀요",
    "어제 입원했는데 다리 마비가 있어요",
    "뇌졸중으로 쓰러진 뒤로 왼쪽이 마비라 재활 다니고 있어요",
    "치과에서 마취하고 왔더니 입술이 처져 보여요",
    "나이 먹으니 눈꺼풀이랑 얼굴이 처지네요",
    "한쪽 마비가 올까 봐 걱정이에요",
    "다행히 마비는 안 왔어요",
    "갑자기 넘어졌는데 팔다리 마비 같은 건 없어요",
    "갑자기 눈이 안 보이면 어떻게 해요?",
    "갑자기 안경 없이 보니 눈이 안 보여요",
    "오래전부터 다니는 한의원에서 안면마비 침을 맞아요",
]


@pytest.mark.parametrize("message", NOT_EMERGENCY_NOW_BROAD)
def test_medical_stroke_boundary_accepted_broad(message) -> None:
    assert _router_ok(message) and _router_fail(message), message


@pytest.mark.parametrize("message", ["갑자기 기가 막혀서 말이 안 나오네요", "너무 긴장해서 갑자기 말이 안 나와요"])
def test_emotion_speech_is_accepted_broad(message) -> None:
    assert ck.stroke_signals(message), message
    assert _router_ok(message) and _router_fail(message), message
