"""글 기분이 부정인 턴의 대답 손질 (2026-12-02, 11-28 전체 점검 M-2·M-3 버그 수정).

M-3: 세 문장 줄이기(COMPANION_REPLY_TRIM, 기본 켬)가 가운데 문장(통증·힘든 이야기를 받아 주는 말)을 버렸다
     → 부정 기분 턴은 줄이지 않는다.
M-2: 시제 고쳐 쓰기(COMPANION_REPLY_TENSE_FIX=rewrite)가 부정 기분 턴의 틀린 공감 문장을 "그러시군요."로 바꿨다
     → 부정 기분 턴은 질문 어미만 고치고, 공감 문장이 틀렸으면 모델 원문을 둔다.
긍정·중립·판단 불가 턴은 전과 같다. 시험 문장은 새로 썼다(판정 세트와 겹치지 않음). LLM 은 스텁이다.
"""
from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.services.companion import reply_service
from app.services.companion.reply_service import generate_reply, rewrite_tense, trim_reply

NEG_MOODS = [{"usable": True, "turnLabel": label} for label in ("슬픔", "화남", "우울")]
# 부정이 아닌 기분: 평온·기쁨, 판단 보류(None), 쓸 수 없는 결과, 기분 없음(risk_first 꺼짐)
NOT_NEG_MOODS = [{"usable": True, "turnLabel": "평온"}, {"usable": True, "turnLabel": "기쁨"},
                 {"usable": True, "turnLabel": None}, {"usable": False, "turnLabel": "슬픔"}, {}, None]


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()

    def set_(**kw):
        for k, v in kw.items():
            monkeypatch.setattr(s, k, v)
    set_(companion_reply_trim=True, companion_reply_strict=False, companion_reply_strict_plan=False,
         companion_reply_last_check=False, companion_reply_tense_fix="off", companion_reply_vague_rewrite=False,
         companion_reply_vague_redo=False, companion_reply_lora=False, companion_llm_retry=0,
         companion_reply_history="off", companion_reply_similar_ratio=0.65)
    monkeypatch.setattr(reply_service.rewrite_counts, "record", lambda *a, **k: None)  # 횟수 DB 를 쓰지 않는다
    return set_


class _OneLlm:
    def __init__(self, text):
        self.text = text

    def generate(self, prompt, **kwargs):
        return self.text


# ── M-3: 부정 기분 턴은 세 문장을 줄이지 않는다 ──

# (어르신 말, 모델 대답, 줄였을 때) - 가운데 문장이 통증·외로움·불안·화남을 받아 준다
THREE_SENTENCES = [
    ("영감 보내고 나니 밥맛이 없어",
     "많이 허전하시겠어요. 밥맛이 없으시면 기운도 빠지셨을 거예요. 오늘은 무엇을 조금 드셨나요?",
     "많이 허전하시겠어요. 오늘은 무엇을 조금 드셨나요?"),
    ("무릎이 쑤셔서 밤새 잠을 못 잤어",
     "밤새 힘드셨겠어요. 무릎이 쑤시면 잠들기도 어려우셨을 거예요. 지금도 무릎이 많이 쑤시세요?",
     "밤새 힘드셨겠어요. 지금도 무릎이 많이 쑤시세요?"),
    ("자식들이 연락이 없어서 적적해",
     "적적하셨겠어요. 연락을 기다리시는 마음이 크셨을 것 같아요. 자식분들과는 언제 통화하셨어요?",
     "적적하셨겠어요. 자식분들과는 언제 통화하셨어요?"),
    ("혈압약을 먹었는지 기억이 안 나서 걱정이야",
     "걱정되셨겠어요. 약 드신 걸 잊으시면 마음이 불안하실 거예요. 혈압약은 보통 언제 드세요?",
     "걱정되셨겠어요. 혈압약은 보통 언제 드세요?"),
    ("옆집이 밤마다 시끄러워서 화가 나",
     "화가 나셨겠어요. 밤마다 시끄러우면 잠도 설치셨을 거예요. 옆집 소리는 몇 시쯤 들리세요?",
     "화가 나셨겠어요. 옆집 소리는 몇 시쯤 들리세요?"),
    ("허리가 아파서 장도 못 봤어",
     "허리가 아프셨군요. 허리 통증이 심하면 걷기도 힘드셨을 거예요. 장은 다음에 언제 보실 거예요?",
     "허리가 아프셨군요. 장은 다음에 언제 보실 거예요?"),
]


@pytest.mark.parametrize("mood", NEG_MOODS)
@pytest.mark.parametrize("transcript,body,trimmed", THREE_SENTENCES)
def test_negative_mood_keeps_all_sentences(settings, mood, transcript, body, trimmed):
    assert trim_reply(body, False, mood) == body


@pytest.mark.parametrize("mood", NOT_NEG_MOODS)
@pytest.mark.parametrize("transcript,body,trimmed", THREE_SENTENCES)
def test_other_moods_still_trimmed(settings, mood, transcript, body, trimmed):
    assert trim_reply(body, False, mood) == trimmed


def test_trim_without_mood_argument_is_unchanged(settings):
    # 기분을 넘기지 않는 호출(예전 호출 모양)은 전과 같이 줄인다
    _, body, trimmed = THREE_SENTENCES[1]
    assert trim_reply(body, False) == trimmed


def test_generate_reply_keeps_pain_sentence_on_negative_turn(settings):
    transcript, body, trimmed = THREE_SENTENCES[1]
    sad = generate_reply(_OneLlm(body), "어젯밤 잘 주무셨어요?", transcript, None, False, 1,
                         text_mood={"usable": True, "turnLabel": "우울"})
    assert (sad.source, sad.text) == ("LLM", body)
    assert "무릎이 쑤시면" in sad.text  # 가운데 통증 문장이 남는다
    calm = generate_reply(_OneLlm(body), "어젯밤 잘 주무셨어요?", transcript, None, False, 1,
                          text_mood={"usable": True, "turnLabel": "평온"})
    assert (calm.source, calm.text) == ("LLM", trimmed)


def test_negative_turn_too_long_still_checked(settings):
    # 줄이지 않은 대답도 길이 규칙은 그대로 본다 (넘으면 부정 기분 대체 문장 쪽으로 간다 - pipeline)
    settings(companion_reply_max_chars=40)
    transcript, body, _ = THREE_SENTENCES[1]
    out = generate_reply(_OneLlm(body), "어젯밤 잘 주무셨어요?", transcript, None, False, 1,
                         text_mood={"usable": True, "turnLabel": "슬픔"})
    assert out.source == "FALLBACK" and "길이 초과" in out.failures


# ── M-2: 부정 기분 턴의 틀린 공감 문장은 "그러시군요."로 바꾸지 않는다 ──

# (어르신 말, 모델 대답, 부정이 아닐 때 고쳐 쓴 결과) - 공감 문장이 앞일을 한 일로 받았다
EMPATHY_WRONG = [
    ("내일 무릎이 아파서 병원 가려고", "병원 다녀오셨다니 다행이에요. 무릎은 좀 나으셨나요?",
     "그러시군요. 무릎은 좀 나아지실까요?"),
    ("다음 주에 영감 산소에 가려고", "산소에 다녀오셨군요. 마음이 많이 아프셨겠어요. 산소에는 누구와 가셨어요?",
     "그러시군요. 마음이 많이 아프셨겠어요. 산소에는 누구와 가실 건가요?"),
    ("주말에 혼자 밥 먹을 거야 아무도 안 온대", "혼자 드셨다니 적적하셨겠어요. 무엇을 드셨어요?",
     "그러시군요. 무엇을 드실 건가요?"),
    ("모레 검사 결과 들으러 병원 가기로 했어 걱정돼", "검사 결과 들으셨군요. 결과는 어떠셨나요?",
     "그러시군요. 결과는 어떠실 것 같으세요?"),
    ("내일 친구 장례식에 가려고", "장례식에 다녀오셨군요. 마음이 무거우셨겠어요. 장례식은 어떠셨나요?",
     "그러시군요. 마음이 무거우셨겠어요. 장례식은 어떠실 것 같으세요?"),
]


@pytest.mark.parametrize("transcript,body,fixed", EMPATHY_WRONG)
def test_rewrite_tense_negative_keeps_original_when_empathy_wrong(transcript, body, fixed):
    assert rewrite_tense(body, transcript) == fixed  # 부정이 아니면 전과 같다
    assert rewrite_tense(body, transcript, negative=True) is None  # 부정이면 모델 원문을 둔다


def test_rewrite_tense_negative_still_fixes_question_only():
    # 공감 문장은 맞고 질문 어미만 틀리면 부정 기분에서도 질문만 고친다 (결과는 부정이 아닐 때와 같다)
    body, transcript = "병원 가신다니 걱정되시겠어요. 무릎은 좀 나으셨나요?", "내일 무릎이 아파서 병원 가려고"
    expected = "병원 가신다니 걱정되시겠어요. 무릎은 좀 나아지실까요?"
    assert rewrite_tense(body, transcript) == expected
    assert rewrite_tense(body, transcript, negative=True) == expected


@pytest.mark.parametrize("mood", NEG_MOODS)
@pytest.mark.parametrize("transcript,body,fixed", EMPATHY_WRONG)
def test_followup_fixes_negative_turn_keeps_empathy(settings, mood, transcript, body, fixed):
    settings(companion_reply_tense_fix="rewrite", companion_reply_vague_rewrite=True)
    out = reply_service._apply_followup_fixes(body, transcript, mood)
    assert "그러시군요" not in out
    assert out == body


@pytest.mark.parametrize("mood", NOT_NEG_MOODS)
def test_followup_fixes_other_moods_unchanged(settings, mood):
    settings(companion_reply_tense_fix="rewrite", companion_reply_vague_rewrite=False)
    transcript, body, fixed = EMPATHY_WRONG[0]
    assert reply_service._apply_followup_fixes(body, transcript, mood) == fixed
