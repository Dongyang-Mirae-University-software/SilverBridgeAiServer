"""2026-12-02 AI #375 기능 점검 후속(BE docs/(2026-12-02) audit-ai-medical-chat-stroke-boundary.md) - 뇌졸중 판정 경계.

사용자 결정 "빼기 규칙 걷어내고 보강": 매체·지난 일·만성 "다녀" 같은 문장 전체 빼기를 없앴고(R-1~R-3 회귀), 응급을 지우는 문맥은
신호 주변 창에서만 본다. 세 층(키워드·라우터 실패 패턴·stroke_signals)이 같은 걱정·가정·정보 기준. R-4 어순·앞뒤 문장 시작 낱말,
R-5 구어 꼴, R-6 "갑자기·방금"이 자세 문맥보다 우선, R-7 오늘 안의 때 낱말, 균형 상실, O-2 실패 경로 119 구급차 줄, P-1~P-5 과잉,
진료과(양쪽 다리 부음 내과·뒷목 정형외과). 점검 문서의 문장과 다른, 같은 갈래의 문장으로 고정한다.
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


EMERGENCY = [
    # R-1 매체 낱말이 있는 본인 상황
    "텔레비전 보니까 갑자기 오른쪽 다리에 힘이 없어요",
    "라디오 듣다가 방송에서 노래 나오는데 갑자기 말이 꼬여요",
    "유튜브에서 노래 듣다가 갑자기 왼손에 감각이 없어졌어요",
    "신문 보는데 갑자기 한쪽 눈이 안 보여요",
    # R-2 지난 일 + 지금 일
    "재작년에 뇌경색 왔었는데 갑자기 왼다리에 힘이 빠져요",
    "옛날에 중풍 맞았었는데 자다가 깨니 오른손이 말을 안 들어요",
    "3년 전에 남편이 수술했었는데 갑자기 입꼬리가 한쪽으로 처졌어요",
    "5년 전에 어머니가 돌아가셨는데 아버지가 방금부터 발음이 이상하게 새요",
    # R-3 "다녀·다니고"
    "시장 다녀오고 나서 아까부터 남편 입꼬리가 비뚤어졌어요",
    "복지관 다니는 엄마가 방금 마비가 왔어요",
    # R-4 어순·문장 경계
    "감각이 오른팔에 갑자기 없어졌어요",
    "힘이 왼다리에 하나도 없어요 아까부터요",
    "아까부터 머리가 멍해요. 오른쪽 입꼬리가 내려갔어요",
    "갑자기 몸이 이상해요. 발음이 자꾸 새요",
    "오른손에 힘이 없네요. 방금부터 그래요",
    "한 시간 전부터 어지러웠어요. 밥을 먹었어요. 왼팔이 안 움직여요",
    # R-5 구어 꼴
    "갑자기 혀가 뻑뻑해서 말이 안 돼요",
    "방금부터 아버지가 말을 어버버해요",
    "갑자기 발음이 제대로 안 돼요",
    "갑자기 오른팔에 힘이 풀렸어요",
    "방금 왼손을 못 쓰겠어요",
    "갑자기 오른다리가 안 움직여요",
    "아까부터 왼쪽 볼에 감각이 없어요",
    "나이가 많은 할머니가 갑자기 입가가 처졌어요",
    "갑자기 말이 꼬여서 당황했어요",
    "아까부터 할아버지가 제 말을 못 알아들으세요",
    # R-6 "갑자기" + 자세 문맥
    "앉아 있다가 갑자기 오른다리가 마비됐어요",
    "짐을 옮기다가 갑자기 한쪽이 마비가 왔어요",
    "무거운 짐을 옮기다가 갑자기 다리가 마비됐어요",
    # R-7 하루 안의 때
    "새벽부터 왼손에 감각이 없어요",
    "오늘 아침부터 오른쪽 팔에 힘이 하나도 없어요",
    "저녁때부터 남편이 말이 꼬여요",
    # O-2 라우터 실패 패턴의 뇌졸중 갈래만 걸리는 꼴 - 두 경로 모두 응급 + 119 구급차 줄
    "갑자기 왼쪽 팔이 저리더니 힘이 빠져요",
    # R-6 "방금"도 자세 문맥보다 우선(사용자 결정)
    "방금 쪼그려 앉아 있다가 다리가 마비됐어요",
    # 균형 상실(사용자 결정 범위 추가)
    "갑자기 어질어질하더니 몸이 한쪽으로 쏠려요",
    "아까부터 아버지가 중심을 못 잡고 비틀거려요",
    "방금 똑바로 걷지를 못하겠어요",
    # 점검 변이 갈래 고정(X01·X07·X08·X09·X13·X16·X19)
    "또 갑자기 왼팔에 힘이 없으면 병원 가야 하나요?",
    "몇 분 전부터 왼손에 감각이 없어요",
    "반 시간 전부터 오른팔에 힘이 없어요",
    "아까부터 발음이 뭉개져요",
    "자고 일어나니 오른팔을 못 움직이겠어요",
    "방금 오른쪽 눈이 뿌옇게 됐어요",
    "아까부터 팔에 힘이 빠지고 저려요",
    "왼팔이 갑자기 또다시 힘이 쭉 빠져요",  # X15 부위 → 갑자기 → 상실(사이가 길어 BARE 갈래 밖)
    # 방향 있는 손·팔은 "안 움직·말을 안 들어"와 사이 6자까지(사용자 결정 B)
    "방금 바느질하는데 왼손이 제멋대로 안 움직여요",
    "갑자기 오른팔이 아까처럼 말을 안 들어요",
]

# 매체·지난 일 이야기 - 빼기 규칙을 걷어냈으므로(2026-12-02 사용자 결정) 안전한 쪽 과잉으로 수용, 두 경로가 같게 응급인지만 고정.
ACCEPTED_OVER = [
    "라디오에서 갑자기 팔에 힘이 빠지면 바로 병원 가라더라고요",
    "다큐에서 할머니가 갑자기 말이 꼬이는 장면을 봤어요",
    "작년에 갑자기 왼손에 감각이 없어졌었어요",
    "드라마 주인공이 갑자기 왼팔에 힘이 빠져서 넘어졌어요",
    # 방향 있는 손·팔 + 사이 낱말 + "안 움직·말을 안 들어"(H041 보강의 대가 - 사용자 결정 B, 안전한 쪽 과잉)
    "갑자기 왼손 장갑이 말을 안 들어요",
    "방금 오른팔 깁스가 안 움직여요",
]

NOT_EMERGENCY = [
    "두 시간 전화 붙잡고 수다 떨었더니 팔에 힘이 없어요",  # 방향 없는 손·팔 힘 빠짐은 시작 낱말이 있을 때만(2026-12-02 흔한 말 측정)
    "두 시간 전화 붙들고 있었더니 팔에 힘이 없어요",  # 방향 없는 손·팔 힘 빠짐은 시작 낱말이 있을 때만(2026-12-02 흔한 말 측정)
    # P-1 "말을 안 들어·안 움직" 사이 주어 - 방향 없는 부위만(방향 있으면 사이 6자 허용, 아래 ACCEPTED_OVER)
    "갑자기 문손잡이가 안 움직여요",
    "방금 오른손잡이용 가위가 힘이 없어서 안 잘려요",
    # P-2 "전화·전기·전혀"
    "삼십분 정도 전혀 쉬지 않고 걸었더니 다리에 힘이 없어요",
    # P-3 가정 질문 - 세 층(키워드·실패 패턴·stroke_signals) 같은 기준
    # P-4 치과·마취
    # P-5 아이·동물 주어
    # 아픔·다침 때문인 움직임 상실·걸음(방향 없음)
    # 감정이 먼저인 말 이상 - 키워드 "말이안나"도 같은 기준
    # 균형 낱말만(시작 낱말 없음)
    # 점검 변이 갈래 고정(X10 감정 "울컥", X11 만성 "한의원")
]


@pytest.mark.parametrize("message", EMERGENCY)
def test_stroke_scope_emergency_both_paths(message) -> None:
    assert _router_ok(message), message
    assert _router_fail(message), message
    assert "chest_stroke" in _actions(message), message


@pytest.mark.parametrize("message", ACCEPTED_OVER)
def test_media_or_past_story_is_same_on_both_paths(message) -> None:
    assert _router_ok(message) and _router_fail(message), message


@pytest.mark.parametrize("message", NOT_EMERGENCY)
def test_stroke_scope_not_emergency(message) -> None:
    assert ck.stroke_signals(message) == [], message
    assert not _router_ok(message), message
    assert not _router_fail(message), message


def test_media_word_does_not_erase_current_sign() -> None:
    # R-1: 매체 이야기와 지금 일이 한 문장에 있어도 지금 일 신호는 남는다(문장 전체 빼기 금지).
    assert "뇌졸중:손팔" in ck.stroke_signals("드라마에서 마비 오는 장면 보다가 갑자기 제 오른팔에 힘이 빠졌어요")
    assert "뇌졸중:얼굴처짐" in ck.stroke_signals("시장 다녀왔는데 아까부터 아내 입이 비뚤어졌어요")


def test_fallback_only_stroke_signal_gets_ambulance_line() -> None:
    # O-2: 라우터 실패 패턴 "말도 좀 꼬여"만 걸리는 꼴(시작 낱말 없음)도 응급이면 119 구급차·운전 금지 줄.
    # 2026-12-02 넓게 잡기: 이제 stroke_signals도 잡아 라우터 성공 경로에서도 응급이다(한 경로만 응급 해소).
    message = "엄마가 어지럽다고 하고 말도 좀 꼬여요"
    assert "뇌졸중:말" in ck.stroke_signals(message)
    assert _router_ok(message)
    assert "뇌졸중:말" in ck.fallback_emergency_signals(message)
    assert _router_fail(message)
    assert "chest_stroke" in _actions(message)


def test_worry_is_same_on_keyword_and_fallback_layers() -> None:
    # 2026-12-02 넓게 잡기: 걱정·가정 빼기를 없앴다 - 세 층 모두 같게 신호다(한 경로만 응급 없음).
    for message in ("한쪽 얼굴이 처질까 봐 무서워요", "갑자기 왼쪽 팔에 힘이 빠질까 봐 걱정돼요", "갑자기 왼쪽 팔에 힘이 빠지면 어떡해요"):
        assert ck.emergency_signals(message), message
        assert _router_ok(message) and _router_fail(message), message


@pytest.mark.parametrize("message", ["방금 팔에 찬 시계가 안 움직여요", "갑자기 손에 든 리모컨이 말을 안 들어요", "아까 팔 밑에 둔 베개가 안 움직여요"])
def test_unsided_limb_with_object_between_is_accepted_broad(message) -> None:
    # 2026-12-02 넓게 잡기: 시작 낱말이 있으면 방향 없는 손·팔 움직임 상실도 사이 8자까지 신호(사물 주어 과잉은 수용).
    assert "뇌졸중:손팔" in ck.stroke_signals(message), message
    assert _router_ok(message), message


def test_limb_power_is_broad_but_unsided_movement_needs_onset() -> None:
    # 2026-12-02 넓게 잡기: 방향 있는 팔다리는 시작 낱말 없이도 신호. 방향 없는 손·팔(힘 빠짐·움직임 상실)은 시작 낱말(앞뒤 문장 포함)이
    #   있을 때만 - "밭일 하고 나니 팔에 힘이 없어요"·오십견이 흔하다(흔한 말 42문장 측정).
    assert "뇌졸중:손팔" not in ck.stroke_signals("밭일 하고 나니 팔에 힘이 하나도 없어요")
    assert "뇌졸중:손팔" in ck.stroke_signals("아까 밥을 먹었어요. 팔에 힘이 없네요")
    assert "뇌졸중:손팔" not in ck.stroke_signals("보름째 어깨가 쑤셔서 팔을 위로 못 올려요")
    assert "뇌졸중:손팔" in ck.stroke_signals("아까부터 어깨가 쑤셔서 팔을 위로 못 올려요")
    assert "뇌졸중:손팔" in ck.stroke_signals("아까 밥을 먹었어요. 왼팔에 힘이 없네요")


@pytest.mark.parametrize("message", ["10분 전에 먹은 약이 쓴 것 같아요", "1시간 전부터 배가 더부룩해요", "오전부터 머리가 지끈거려요"])
def test_onset_words_alone_are_not_emergency(message) -> None:
    assert ck.stroke_signals(message) == [], message


# ---- 진료과(사용자 결정 범위 추가) ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("message", ["양 발목이 퉁퉁 부었어요", "두 다리가 저녁마다 부어요", "종아리가 양쪽 다 부었어요"])
def test_both_legs_swelling_is_internal_medicine(message) -> None:
    assert ck.symptom_department(message) == "내과", message
    assert M.answer_department(message) == "내과", message


@pytest.mark.parametrize("message", ["오른쪽 발목을 접질려서 부었어요", "발목이 삐끗해서 부었어요"])
def test_one_ankle_swelling_stays_orthopedics(message) -> None:
    assert ck.symptom_department(message) == "정형외과", message


@pytest.mark.parametrize("message", ["뒷목이 땡기고 뻐근해요", "목덜미가 뻣뻣해요", "아침에 일어나니 목에 담이 걸렸어요", "뒷목이 아파요", "뒷 목이 아파요"])
def test_back_of_neck_is_orthopedics(message) -> None:
    assert ck.symptom_department(message) == "정형외과", message
    assert "cough_red_flag" not in [name for name, _ in M.drug_direct_sentences(message, "")], message


@pytest.mark.parametrize("message", ["목이 칼칼하고 아파요", "목감기가 심해요"])
def test_throat_stays_ent(message) -> None:
    assert ck.symptom_department(message) == "이비인후과", message


def test_sudden_severe_back_neck_pain_still_emergency() -> None:
    # 기존 응급(벼락 두통·갑작스런 심한 뒷목 통증 꼴)은 진료과 변경과 상관없이 그대로.
    assert ck.emergency_signals("갑자기 망치로 맞은 것처럼 뒷목이 아파요")


# 2026-12-02 사용자 결정 "빼기 없애고 넓게 잡기"(BE docs/(2026-12-02) fix-ai-stroke-broad.md): 응급을 지우던 빼기(정보 질문·가정·걱정·
# 부정·만성·치과·마취·자세·노화·안경·감정·아이·동물·아픔)를 세 층 모두에서 없앴다. 아래 문장의 119는 안전한 쪽의 과잉으로 수용하고
# 두 경로가 같게 응급인지만 고정한다.
NOT_EMERGENCY_NOW_BROAD = [
    "갑자기 손 장갑이 말을 안 들어요",
    "방금 팔에 찬 시계가 안 움직여요",
    "만일 갑자기 말이 꼬이면 병원 가야 하나요?",
    "갑자기 왼팔에 힘이 없으면 뭐부터 해야 하나요?",
    "만약 발음이 이상하면 어떻게 해야 하나요?",
    "한쪽 팔이 저리면 어떻게 해야 하나요?",
    "입이 돌아갈까 봐 걱정이에요",
    "방금 마취 주사 맞고 와서 발음이 새요",
    "아까 손자가 제 말을 못 알아들은 척해요",
    "아까부터 어깨가 쑤셔서 팔이 안 올라가요",
    "아까 무릎이 아파서 똑바로 못 걷겠어요",
    "아까 너무 긴장해서 말이 꼬여요",
    "너무 황당해서 말이 안 나와요",
    "요즘 걸을 때 중심을 잘 못 잡아요",
    "아까 울컥해서 말이 잘 안 나와요",
    "안면마비로 한의원 다니는데 아까 보니 입꼬리가 처져 있어요",
]


@pytest.mark.parametrize("message", NOT_EMERGENCY_NOW_BROAD)
def test_medical_stroke_exclusion_scope_accepted_broad(message) -> None:
    assert _router_ok(message) and _router_fail(message), message
