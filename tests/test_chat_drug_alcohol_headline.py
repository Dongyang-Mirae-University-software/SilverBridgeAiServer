"""약 복용 중 술 질문의 답(2026-12-01 사용자 지적) - "놓친 약" 머리줄·정리 줄 노출·막연한 답.

재현: "내가 무릎에 아파 약을 먹는데 술 마셔도 되나?"에 핵심 한 줄이 프롬프트 예시 2를 베낀
"약 이름을 가지고 약사에게 놓친 약을 어떻게 드실지 확인해 주세요."가 되고, 본문에 "증상: … / 특징: …" 줄이 나왔다.
합성 예문만 쓴다(실제 상담 없음). 모델 출력은 그 화면의 모델 칸을 그대로 흉내 낸다.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.config import Settings
from app.services import chat_layout
from app.services.medical_llm_service import DRUG_ALCOHOL_SENTENCES, MedicalLlmService as M

COPIED = "약 이름을 가지고 약사에게 놓친 약을 어떻게 드실지 확인해 주세요."
DIRECT = "술을 피하"


class _Loader:
    def __init__(self, **fields: str) -> None:
        self.fields = {"empathy": "", "symptoms": "", "features": "", "advice": "", "reply": "", **fields}
        self.state = SimpleNamespace(model_name="fake-medgemma")

    def ensure_loaded(self) -> None:
        return None

    def generate_structured_text(self, system_prompt: str, user_prompt: str, prefill: str = "", **kwargs) -> str:  # noqa: ARG002
        return json.dumps(self.fields, ensure_ascii=False)


# 사용자 화면의 모델 칸(그대로)
_SCREEN = dict(
    empathy="무릎 통증으로 약을 복용 중이시군요. 술 마셔도 괜찮은지 궁금하시겠어요.",
    symptoms="무릎 통증",
    features="약 복용 문의 (술 마셔도 괜찮은지)",
    advice=f"술 마시는 것은 약의 효과를 떨어뜨리거나 부작용을 일으킬 수 있어요. {COPIED}",
)


def _answer(message: str, proxy: bool = False, **fields: str) -> dict[str, Any]:
    raw = M(Settings(), _Loader(**(fields or _SCREEN))).generate(message, {}, [], intent="medical_advice", proxy=proxy)
    return chat_layout.apply(dict(raw), DRUG_ALCOHOL_SENTENCES)


@pytest.mark.parametrize("message", [
    "내가 무릎에 아파 약을 먹는데 술 마셔도 되나?",
    "무릎 아파서 약 먹고 있는데 맥주 한 잔 해도 돼요?",
    "허리 약 먹는 중인데 소주 마셔도 괜찮아요?",
    "관절약 먹는데 막걸리 마셔도 되나요",
    "소염진통제 먹고 술 마시면 안 돼?",
    "이부프로펜 먹었는데 와인 한 잔 괜찮을까요",
])
def test_drug_alcohol_answer_starts_with_direct_answer(message) -> None:
    out = _answer(message)
    headline = out["layout"]["headline"]
    assert DIRECT in headline and "약사" in headline, headline
    assert "놓친 약" not in out["reply"]
    assert "· 증상:" not in out["reply"] and "· 특징:" not in out["reply"]


def test_painkiller_rule_names_stomach_and_liver() -> None:
    out = _answer("소염진통제 먹고 술 마시면 안 돼?")
    assert "위가 헐거나 피가 날" in out["reply"] and "간에 부담" in out["reply"]


def test_proxy_uses_carer_sentence() -> None:
    out = _answer("엄마가 무릎 약 드시는데 술 드셔도 돼요?", proxy=True)
    assert "어르신이" in out["layout"]["headline"] and DIRECT in out["layout"]["headline"]


@pytest.mark.parametrize("message,rule", [
    ("무릎 아파 약 먹는데 술 마셔도 돼?", "general"),
    ("진통제 먹고 맥주 마셔도 돼?", "painkiller"),
    ("관절 약 먹는 중에 소주 괜찮아?", "painkiller"),
    ("타이레놀 먹고 술 마셔도 돼?", "acetaminophen"),          # 6종이 맞으면 그 규칙만
    ("혈압약이랑 진통제 먹는데 술 마셔도 돼?", "blood_pressure"),
])
def test_fallback_rules_only_when_no_specific_rule(message, rule) -> None:
    names = [r.name for r in M.drug_alcohol_rules(message)]
    assert rule in names
    if rule not in ("general", "painkiller"):
        assert not {"general", "painkiller"} & set(names)
    else:
        assert len(names) == 1


@pytest.mark.parametrize("message", [
    "예약했는데 술 마셔도 돼요?",        # 예약은 약이 아니다
    "약속 있어서 술 마셔야 해요",
    "약주 한 잔 해도 될까요",            # 약주는 술
    "수술 뒤에 약 먹어도 돼요?",          # 술 없음
])
def test_fallback_rules_do_not_fire_on_non_drug_words(message) -> None:
    assert M.drug_alcohol_rules(message) == []


def test_missed_dose_question_keeps_example_sentence() -> None:
    # 실제로 약을 빠뜨린 질문에서는 같은 문장이 맞는 말이라 그대로 둔다.
    reply = f"걱정되셨겠어요.\n{COPIED}"
    out, removed = M.drop_missed_dose_copy("관절약을 깜빡했는데 내일 두 번 먹어도 돼요?", reply)
    assert removed == 0 and COPIED in out


@pytest.mark.parametrize("message", [
    "감기약이랑 혈압약 같이 먹어도 돼요?",
    "무릎이 시큰거려요 약 먹어도 될까요",
])
def test_copied_missed_dose_sentence_dropped_elsewhere(message) -> None:
    out, removed = M.drop_missed_dose_copy(message, f"공감 문장이에요.\n{COPIED}")
    assert removed == 1 and "놓친 약" not in out
    assert "약사" in out or "병원" in out or "진료" in out  # 권유가 빠지면 일반 권유 한 줄로 채운다


def test_ordinary_symptom_answer_keeps_summary_lines() -> None:
    # 약 질문이 아닌 일반 증상 답의 정리 줄은 그대로다.
    raw = M(Settings(), _Loader(
        empathy="허리가 아프셔서 힘드셨겠어요. 말씀해 주신 내용을 정리했어요.", symptoms="허리 통증 (사흘째)",
        features="앉아 있으면 심해짐", advice="정형외과 진료를 권해드려요. 며칠이 지나도 나아지지 않으면 꼭 진료를 받아 보세요.",
    )).generate("허리가 사흘째 아프고 앉아 있으면 더 아파요", {}, [], intent="medical_advice")
    assert "· 증상: 허리 통증 (사흘째)" in raw["reply"] and "· 특징: 앉아 있으면 심해짐" in raw["reply"]


# --- 2026-12-02 #376 기능 점검 반영 (H-1·H-2·M-1·M-2) ---

@pytest.mark.parametrize("message", [
    "술 마시고 약한 두통이 있어요",            # 약한
    "약 1시간 전에 술 마셨는데 머리가 아파요",  # 대략의 약
    "허리 약간 아픈데 술 마셔도 돼?",           # 부위 + 약간
    "무릎 약간 붓는데 맥주 괜찮아?",
    "치약 묻은 컵으로 소주 마셨어요",
    "계약 끝나고 술 한잔 했어요",
    "약 있는데 술은 안 마셔요 무릎이 아파요",   # 먹는다는 말이 약 뒤에 없다
])
def test_fallback_rules_need_real_drug_intake(message) -> None:
    # H-1: 약이 아닌 "약"이 약 + 술로 잡히면 일반 증상 답의 후처리(진료과 안내 등)가 꺼진다.
    assert M.drug_alcohol_rules(message) == []


@pytest.mark.parametrize("message,rule", [
    ("한약 먹는데 술 마셔도 돼요?", "general"),
    ("엄마가 처방받은 약이 있는데 술 드셔도 돼요?", "general"),
    ("허리 약 챙겨 먹는데 소주 한 잔 돼?", "painkiller"),
])
def test_fallback_rules_still_catch_real_drug_questions(message, rule) -> None:
    assert [r.name for r in M.drug_alcohol_rules(message)] == [rule]


@pytest.mark.parametrize("message", [
    "엄마가 아침 약을 못 드셨는데 저녁에 두 번 드셔도 돼요?",
    "아버지가 혈압약을 잊으셨는데 지금 드려도 될까요",
    "어머니가 약을 안 드셨는데 어떻게 해요",
    "할머니가 점심 약을 빼먹으셨어요",
])
def test_carer_missed_dose_question_keeps_sentence_and_gets_timing(message) -> None:
    # H-2: 보호자 말투의 놓친 약 질문에서는 맞는 안내를 지우지 않고 직접 안내(missed_dose_timing)가 붙는다.
    out, removed = M.drop_missed_dose_copy(message, f"걱정되셨겠어요.\n{COPIED}")
    assert removed == 0 and COPIED in out
    assert "missed_dose_timing" in [name for name, _ in M.drug_direct_sentences(message, "걱정되셨겠어요.", proxy=True)]


def test_spaced_medication_word_after_yo_is_medication_question() -> None:
    # M-2: 공백을 빼면 "…요 약"이 "요약"이 된다.
    assert M.is_medication_question("무릎이 시큰거려요 약 먹어도 될까요")
    assert not M.is_medication_question("회의 내용을 요약해 주세요")


@pytest.mark.parametrize("message", [
    "당뇨약 먹는데 술 마셔도 돼요?",
    "수면제 먹고 술 마셔도 돼?",
    "타이레놀 먹었는데 맥주 괜찮아요?",
    "와파린 먹는 중인데 소주 마셔도 돼요?",
    "혈압약 먹는데 막걸리 한 잔 돼요?",
    "항생제 먹는 중에 술 마셔도 돼?",
])
def test_specific_rule_headline_mentions_alcohol(message) -> None:
    # M-1: 6종도 핵심 한 줄이 "드시기 전에 의사·약사와 상의하세요"가 아니라 술에 대한 답이다.
    for proxy in (False, True):
        headline = _answer(message, proxy=proxy)["layout"]["headline"]
        assert "술" in headline, (message, proxy, headline)


def test_false_positive_is_not_answered_as_drug_alcohol() -> None:
    out = _answer("술 마시고 약한 두통이 있어요", empathy="머리가 아프셔서 힘드시겠어요.", symptoms="두통",
                  features="음주 뒤", advice="물을 충분히 드시고 쉬어 보세요.")
    assert out["meta"]["drugAlcohol"] is False
    assert "술을 피하시고" not in out["reply"]


# --- 2026-12-02 #378 기능 점검 반영 (H-A·M-A·L-A·L-B) ---

@pytest.mark.parametrize("message,rule", [
    ("먹는 약이 있는데 술 마셔도 될까요?", "general"),
    ("복용 중인 약이 있는데 소주 한잔 해도 돼요?", "general"),
    ("처방받은 약 있는데 맥주 괜찮아요?", "general"),
    ("병원에서 받은 약 있는데 술 마셔도 되나", "general"),
    ("약을 아침저녁으로 꼬박꼬박 먹는데 술 마셔도 돼요?", "general"),
    ("약 묵는데 술 마셔도 되나", "general"),
    ("허리약을 하루 두 번씩 꼬박꼬박 먹는데 술 돼요?", "painkiller"),
    ("매일 먹는 무릎약 있는데 소주 괜찮아?", "painkiller"),
])
def test_fallback_rules_catch_intake_before_or_far_from_drug(message, rule) -> None:
    # H-A: 먹는다는 말이 약 앞에 오거나 12자보다 멀면 약 + 술 규칙을 타지 않아 "한두 잔 괜찮아요"가 남았다.
    assert [r.name for r in M.drug_alcohol_rules(message)] == [rule]


def test_intake_before_drug_drops_allowance_sentence() -> None:
    out = _answer("먹는 약이 있는데 술 마셔도 될까요?", empathy="술 생각이 나셨군요.", symptoms="", features="",
                  advice="한두 잔 정도는 괜찮아요. 너무 많이 드시지는 마세요.")
    assert out["meta"]["drugAlcohol"] is True
    assert "한두 잔 정도는 괜찮아요" not in out["reply"]
    assert DIRECT in out["layout"]["headline"]


@pytest.mark.parametrize("message", [
    "약 한 시간 전에 술 마셨는데 속이 쓰려요",   # 대략의 약(한글 수사)
    "약사 선생님이랑 술 한잔 했어요",
    "밥 먹고 약간 쉬었다가 술 마셔도 돼?",       # 먹는다는 말 뒤의 약간
])
def test_fallback_rules_still_skip_non_drug_words(message) -> None:
    assert M.drug_alcohol_rules(message) == []


@pytest.mark.parametrize("message", [
    "어머니가 기력이 약하셔서 식사를 잘 못 드세요",
    "요즘 약간 입맛이 없어 아침을 거르셨어요",
    "약 먹는 걸 안 잊으려고 알람 맞췄어요",
    "약 놓치지 않으려면 어떻게 해요",
    "병원 예약을 잊어버렸어요",
])
def test_not_missed_dose_question(message) -> None:
    # M-A: 약이 아닌 "약"이나 예방 질문에 놓친 약 안내가 붙지 않고, 베낀 "놓친 약" 문장은 지운다.
    names = [name for name, _ in M.drug_direct_sentences(message, "말씀 감사해요.", proxy=True)]
    assert "missed_dose_timing" not in names and "double_dose" not in names
    _, removed = M.drop_missed_dose_copy(message, f"걱정되셨겠어요.\n{COPIED}")
    assert removed == 1


@pytest.mark.parametrize("message", [
    "약 한 알을 깜빡했는데 지금 먹어도 돼요?",     # 공백을 빼면 "약한알"
    "어머니가 아침 약을 못 드셨는데 지금 드려도 돼요",
])
def test_real_missed_dose_still_detected(message) -> None:
    names = [name for name, _ in M.drug_direct_sentences(message, "걱정되셨겠어요.", proxy=True)]
    assert "missed_dose_timing" in names


def test_spaced_weak_is_not_medication_question() -> None:
    # L-A: 띄어 쓴 "약 해"는 약이 아니다(증상·특징 정리 줄이 숨었다).
    assert not M.is_medication_question("기운이 약 해서 뭘 먹으면 좋아요")
    assert M.is_medication_question("무릎이 시큰거려요 약 먹어도 될까요")


def test_new_fixed_sentences_survive_drop_rules() -> None:
    # 새 고정 문장이 약 + 술 빼기 규칙(허용·임의 조절·예시 베끼기)에 걸려 스스로 지워지지 않는다.
    for message in ("진통제 먹고 맥주 마셔도 돼?", "무릎 아파 약 먹는데 술 마셔도 돼?"):
        rule = M.drug_alcohol_rules(message)[0]
        for proxy in (False, True):
            sentence = rule.sentence.pick(proxy)
            out, dropped, _ = M.apply_drug_alcohol_rules(message, sentence, proxy)
            assert not dropped, (rule.name, proxy, dropped)
            assert sentence in out
