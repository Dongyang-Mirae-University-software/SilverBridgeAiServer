from __future__ import annotations

import contextlib
import json
import re
import logging
import time
from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from uuid import uuid4
from typing import Any

from sqlalchemy.orm import Session  # pyright: ignore[reportMissingImports]

from app.models.chat_log import ChatLog
from app.core.config import get_settings
from app.schemas.chat_schema import ChatHistoryItem, ChatRequest, UiOption, UiPayload, UiSelection
from app.services.reservation_api_client import get_reservation_api_client
from app.services.reservation_credential_service import (
    get_reservation_credential_service, proxy_purged_since, purged_since, recently_proxy_purged, recently_purged)
from app.services.chat_deadline import ChatDeadlineExceeded, chat_deadline, tighter_deadline
from app.services.chat_router_service import ROUTER_RESERVE_SEC, get_chat_router_service
from app.services import follow_up_questions, followup_answer_chips, followup_steps
from app.services.claude_structured_client import failure_cause
from app.services.router_failure_monitor import failure_kind, get_router_failure_monitor
from app.services import chat_keywords, chat_layout, reservation_target
from app.services.medical_llm_service import (
    DEGRADED_NOTICES, DRUG_ALCOHOL_SENTENCES, MedicalLlmService, get_medgemma_loader, get_medical_llm_service)
from app.services.reservation_confirm_flow import CONFIRM_FIELDS, fresh_flow_state, fresh_pending_action
from app.services.reservation_intake import CHANGE_DATE_OPTION, PICK_CALENDAR_OPTION, RETRY_SLOTS_OPTION, _find_department
from app.services.reservation_orchestrator import (
    MORE_SIDO_OPTION,
    OTHER_DEPARTMENT_OPTION,
    OTHER_HOSPITAL_OPTION,
    OTHER_REGION_OPTION,
    TYPE_LOCATION_OPTION,
    ReservationOrchestrator,
    _is_plain_yes,
    get_reservation_orchestrator,
)

_KST = ZoneInfo("Asia/Seoul")
_MEDGEMMA_GENDERS = frozenset({"MALE", "FEMALE"})


def _age_from_birth_date(birth_date: str) -> int | None:
    """YYYY-MM-DD(또는 YYYYMMDD) 생년월일 -> KST 오늘 기준 만 나이. 형식이 다르거나 범위 밖이면 None."""
    digits = re.sub(r"\D", "", birth_date or "")
    if len(digits) != 8:
        return None
    try:
        born = date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return None
    today = datetime.now(_KST).date()
    age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
    return age if 0 <= age <= 130 else None


_LOG = logging.getLogger(__name__)


def _elapsed_ms(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)


def _utc_iso(value: datetime) -> str:
    """상담 기록 시각을 UTC 표시("Z")가 붙은 ISO 문자열로. created_at 은 datetime.utcnow()(시간대 없는 UTC)로
    저장되는데 isoformat() 그대로 내보내면 받는 쪽이 현지 시각으로 읽어 한국에서 9시간 이르게 보였다(FE 실측 2026-11-12).
    저장 값은 바꾸지 않고 내보낼 때만 붙인다. 시간대가 있는 값이면 UTC로 바꿔 같은 형식으로."""
    aware = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return aware.isoformat().replace("+00:00", "Z")


def _origin(exc: BaseException) -> str:
    """예외가 난 마지막 프레임의 파일:줄. 예외 문구(값이 섞일 수 있음) 없이 원인 위치만 남긴다."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is None:
        return "?"
    return f"{tb.tb_frame.f_code.co_filename.rsplit('/', 1)[-1]}:{tb.tb_lineno}"


# 오케스트레이터에 넘긴 입력값이 응답 meta 로 되돌아온다. 챗 기록(context_json)에는 남기지 않는다:
# 예약 API 키(자격 증명), 직전 턴 상태 사본(storedFlow - 같은 기록이 이미 직전 행에 있음), 사용자 원문(message 컬럼에 있음),
# 버튼으로 입력했던 환자 이름·전화(storedContact - 원래 기록의 message 에 있음).
_UNSTORED_META_KEYS = ("reservationApiKey", "storedFlow", "rawMessage", "storedContact", "awaitingField")
# 위기 고정 응답 직후 첫 일반 턴(예약 재개·증상·일반 대화) 답 맨 앞에 붙이는 한 줄(2026-10-25 예약, 2026-10-26 점검 H-1로 확장).
_CRISIS_FOLLOWUP = "힘드시면 언제든 자살예방 상담전화 109(24시간)에 이야기해 보세요."
# 라우터 실패 시 앞 턴 위기에 이어지는 짧은 말로 볼 최대 길이(공백 제외, 점검 M-1).
_CRISIS_CONTINUE_MAX_CHARS = 12
# 그 짧은 말 중 감사 표현은 위기가 이어지는 말로 보지 않는다(일반 폴백 + 109 한 줄, 2026-10-27).
# 작별 인사("안녕"·"잘 있어")는 위기 신호일 수 있어 넣지 않는다.
_CRISIS_CONTINUE_EXCLUDED = re.compile(r"고마|고맙|감사")
# 응급 키워드가 든 문장은 라우터를 이만큼만 기다린다(초, 2026-10-29 점검 L-4). 넘기면 라우터 실패 경로(키워드 분류 → 119 안내)로 간다.
# 라우터를 건너뛰지 않는 이유: 응급 키워드 문장도 라우터가 자해로 판정할 수 있다(예: 과다 복용).
_EMERGENCY_ROUTER_WAIT_SEC = 15.0
# 대화 이력은 요청의 history(클라이언트 값)가 아니라 서버 챗 기록에서 만든다(2026-10-28 S-7).
# 길이는 FE가 보내던 최대 24개(사용자·assistant 항목)와 같고, 각 단계는 지금처럼 그 안에서 다시 자른다.
_SERVER_HISTORY_ITEMS = 24
# 같은 사용자의 최근 기록 몇 건을 훑을지 - 다른 세션·다른 피보호자 상담이 사이에 끼어도 이번 세션 12턴을 찾을 만큼.
_SERVER_HISTORY_SCAN_ROWS = 60
# 버튼 턴은 FE 화면처럼 선택값을 사용자 말로 넣는다. 확인·취소·목록 버튼(토큰·ID 값)과 "다른 지역"·"다른 날짜"는 뺀다.
# 환자 이름·전화(patient_name·phone)는 넣지 않는다 - 저장 초안에 이미 있고, 이력은 라우터·추출(Claude)로 나간다(2026-10-29 점검 L-1).
_HISTORY_UI_FIELDS = frozenset({"hospital", "hospital_confirm", "department", "date", "time", "location", "location_confirm"})
# 화면 이동용 버튼 값(다른 지역·다른 시·도·직접 입력·다른 진료과·다시 불러오기)도 사용자 말이 아니라 뺀다(2026-11-04 점검 L-1).
_HISTORY_SKIP_VALUES = frozenset({
    OTHER_REGION_OPTION, CHANGE_DATE_OPTION, MORE_SIDO_OPTION, TYPE_LOCATION_OPTION, OTHER_DEPARTMENT_OPTION, RETRY_SLOTS_OPTION,
    PICK_CALENDAR_OPTION, OTHER_HOSPITAL_OPTION,
})
_CONTACT_UI_FIELDS = frozenset({"patient_name", "phone"})
_UI_LOG_RE = re.compile(r"^\[선택\] ([^:]+): (.*)$", re.S)
# 직전 턴이 응급(high)이었는데 이번 턴은 일반 답일 때 끝에 붙이는 한 줄(2026-10-29, 시험지 mt.01 "이제 좀 괜찮아졌어요" - 사용자 결정 (b)).
_EMERGENCY_FOLLOWUP = "증상이 다시 생기거나 심해지면 바로 119에 전화하세요."
# 의료·예약과 무관한 질문의 고정 안내(2026-11-08 사용자 승인 문구). 모델을 부르지 않는다.
_OFF_TOPIC_REPLY = (
    "저는 건강 상담과 병원 예약을 도와드리는 AI 도우미라서 그 질문에는 답해 드리기 어려워요. "
    "몸이 불편한 곳이나 드시는 약, 병원 예약에 대해 물어봐 주세요."
)
# 되묻기 다음 턴이라도 인사·마무리 말이면 앞 증상과 잇지 않는다(C-1).
# 종료 낱말이 하나라도 있어야 종료 후보다(없으면 늘 이어 붙인다). 반말·사투리 줄기까지(2026-11-04 점검 L-1: "됐어"·"괜찮아"·"수고하세요").
_FOLLOWUP_CLOSE_WORDS = re.compile(r"고마|고맙|감사|괜찮아|괜찮습|됐어|됐다|됐습|됐네|안녕|그만|수고하|잘\s*있어|잘\s*계세요")
# 되묻기 다음 턴의 종료 판단(2026-11-04): 종료 낱말이 있어도 문장 전체가 인사·종료일 때만 종료로 본다.
# "며칠 됐어요"(기간 답)·"충혈됐어요"·"열은 없고 괜찮아요"(정도 답)·"그만큼 심하진 않아요"는 되묻기에 대한 답이라 앞 질문과 이어 붙인다.
# 종료 표현과 맞장구를 지우고, 한글 음절·영문·숫자가 아닌 기호(이모지·ㅠ·ㅇㅋ·:) 등)를 뺀 뒤 남는 글자가 없으면 종료다.
# 종료 표현은 줄기 + 어미 0~3글자(고마워유·감사해유·고맙구먼·고마웡 - 2026-11-04 점검 M-1, #167이 이런 인사를 놓친 퇴행).
_CLOSING_PHRASES = re.compile(
    # 띄어 쓴 어미는 정해진 것만("감사 합니다") - 아무 글자나 허용하면 "감사 열나요"의 증상까지 지운다
    r"감사\s+(합니다|해요|드려요|드립니다)|고맙\s+습니다|고마[워웡운][가-힣]{0,3}|고맙[가-힣]{0,3}|감사[가-힣]{0,4}|됐[어다네습][가-힣]{0,3}|괜찮[아습][가-힣]{0,3}|수고하[가-힣]{0,4}|"
    r"잘\s*(있어요|있어|계세요|가세요|가요)|안녕히\s*(계세요|가세요)|안녕[가-힣]{0,3}|"
    # "그만"은 홀로 쓴 낱말만 - "그만그만해요"(정도 답)·"그만큼"이 지워지지 않게
    r"(?<![가-힣])그만\s*(할게요|할래요|하겠습니다|해요|할게|할래|해|요)?(?![가-힣])"
)
_CLOSING_FILLERS = re.compile(
    r"(?i)네|예|응|아이고|알겠어요|알겠습니다|알겠어|알았어요|알았어|오케이|아|이제|그럼|정말|진짜|너무|많이|잘|okay|ok|thanks|thx"
)
_NOT_LETTER = re.compile(r"[^가-힣A-Za-z0-9]")


def _is_closing_message(message: str) -> bool:
    """되묻기 다음 턴 문장이 인사·종료뿐인가 - 그러면 앞 질문과 이어 붙이지 않는다."""
    if not message or not _FOLLOWUP_CLOSE_WORDS.search(message):
        return False
    rest = _NOT_LETTER.sub("", _CLOSING_FILLERS.sub("", _CLOSING_PHRASES.sub("", message)))
    return not rest
# 단계 되묻기 도중 라우터가 실패한 턴: 예약 낱말을 부정으로 말한 답("예약은 안 했어요")은 예약 요청이 아니다(2차 전체 점검 I-5).
_RESERVATION_NEGATED = re.compile(r"(예약|접수)[은는을를도이가]?\s*(아직\s*)?(안|못)\s*(했|해|하|됐|돼|되|잡)|(예약|접수)[가-힣\s]{0,6}(않|없|아니)")


def _medgemma_enabled() -> bool:
    """MedGemma 스위치가 켜져 있는가(관리자 끄기 포함). 읽지 못하면 켜진 것으로 본다(지금 동작 그대로)."""
    try:
        return bool(get_medgemma_loader().enabled)
    except Exception:  # noqa: BLE001
        return True


# 직전 기록 확인 함수에 "아직 안 읽음"을 알리는 값 - 요청 처음에 한 번 읽은 기록을 나눠 쓴다(점검 L-3).
_FETCH = object()


def _persistable_meta(meta: Any) -> dict:
    if not isinstance(meta, dict):
        return {}
    return {k: v for k, v in meta.items() if k not in _UNSTORED_META_KEYS}


# 챗 기록(context_json)의 userContext 에는 다시 읽는 키만 남긴다(2026-11-17 개인정보 점검 H-1).
# wardId - 대리 상담 판정(_row_ward_id)·탈퇴/연결 해제 대리 기록 삭제(_proxy_ward_ids), role - 관리자 통계 역할별 집계.
# 이름·전화·주소·생년월일 등 프로필은 이번 턴 처리(예약 계정·초안·MedGemma·지역)에만 요청 값으로 쓰고 저장하지 않는다.
# 허용 목록이라 요청 context 에 새 키가 늘어도 자동으로 빠진다 - 차단 목록으로 바꾸지 말 것.
_STORED_USER_CONTEXT_KEYS = ("role", "wardId")


def _persistable_user_context(user_context: Any) -> dict:
    if not isinstance(user_context, dict):
        return {}
    return {k: user_context[k] for k in _STORED_USER_CONTEXT_KEYS if user_context.get(k) not in (None, "")}


def _mark_generation_failed(result: dict) -> dict:
    """생성 실패로 고정 안내가 나간 턴 표시(챗 기록 upstreamMeta.generationFailed). 자해 고정 응답처럼 engine 이 fallback 이
    아니어도 집계(/chat/stats fallbackReplies)가 실패 턴으로 셀 수 있게 한다. 응답 필드는 바뀌지 않는다."""
    meta = result.get("meta")
    result["meta"] = {**meta, "generationFailed": True} if isinstance(meta, dict) else {"generationFailed": True}
    return result


def _json_safe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in value]
    return value


class ChatService:
    """
    의료 챗 상담 서비스.
    - 1순위: MedGemma LLM (대화 이력 반영)
    - 2순위: 키워드 기반 fallback (모델 미로드/오류 시)
    """

    def __init__(self) -> None:
        self._settings = get_settings()

    EMERGENCY_KEYWORDS = MedicalLlmService.EMERGENCY_KEYWORDS  # 단일 출처
    HIGH_RISK_KEYWORDS = chat_keywords.RED_FLAG_KEYWORDS  # 단일 출처(H-1)
    RESERVATION_KEYWORDS = chat_keywords.RESERVATION_KEYWORDS

    def process_message(self, db: Session, payload: ChatRequest) -> dict:
        # 요청 하나의 전체 마감(CHAT_DEADLINE_SEC, O-3). 라우터·예약 추출·예약 API·생성 대기가 남은 시간만큼만 기다린다.
        with chat_deadline():
            return self._process_message(db, payload)

    def _process_message(self, db: Session, payload: ChatRequest) -> dict:
        started = time.perf_counter()
        # 이 턴이 시작된 시각 - 저장 직전에 "시작한 뒤에 회원 데이터가 지워졌는가"를 본다(2차 전체 점검 I-7).
        turn_started = time.monotonic()
        # 구간 시간(ms). 거치지 않은 구간은 None. 챗 기록 upstreamMeta.timing 과 [CHAT-TIMING] 로그에만 남는다(응답 필드 아님).
        timing: dict[str, int | None] = {"routerMs": None, "llmMs": None, "reservationMs": None}
        message = (payload.message or "").strip()
        ui_selection = None
        if payload.uiSelection:
            ui_selection = {
                "field": payload.uiSelection.field.strip(),
                "value": payload.uiSelection.value.strip(),
            }
        if not message and not ui_selection:
            raise ValueError("메시지를 입력해 주세요.")

        session_id = (payload.sessionId or "").strip() or f"chat-{uuid4().hex[:12]}"
        user_context = self._build_user_context(payload)
        # 피보호자 본인 상담이면 답을 짧게(2026-11-04). role 은 BE 가 서버 값으로 넣는다 - 보호자(대리 상담 포함)·없음은 그대로.
        ward_reader = self._is_ward_reader(user_context)
        ward_id = (payload.context.wardId or "").strip() if payload.context and payload.context.wardId else ""
        # 대리 상담 판정에 쓸 문장 - 되묻기에 답한 턴은 "앞 질문 / 이번 답"으로 바꾼다(2026-11-01 점검 M-1).
        proxy_text = message
        # 요청의 history 는 읽지 않는다 - 조작한 assistant 발화·지운 자해 발화로 경로·위기 응답·예약 값이 바뀌지 않게(S-7).
        # 아래 모든 단계(라우터·예약 추출·규칙 초안·MedGemma·위기 근거·대체 응답)가 payload.history 를 쓰므로 여기서 바꿔 끼운다.
        # 읽은 기록은 일반 값으로 옮겨 두고 트랜잭션을 끝낸다 - 라우터·MedGemma·예약 서비스를 기다리는 동안(최대 110초)
        # DB 연결을 쥐고 있지 않게(2차 전체 점검 R-2). 이 뒤로는 ORM 객체를 다시 읽지 않는다.
        recent_logs = [
            SimpleNamespace(id=row.id, message=row.message, context_json=row.context_json, reply=row.reply, risk_level=row.risk_level)
            for row in self._recent_logs(db, payload.userId)
        ]
        self._release_db(db)
        latest_log = recent_logs[0] if recent_logs else None
        history = self._server_history(db, payload.userId, session_id, ward_id, rows=recent_logs)
        # 버튼으로 입력했던 환자 이름·전화 - 이력(Claude)에는 넣지 않고, 저장 초안이 없을 때 예약 흐름이 빈 칸만 채운다(2026-10-29 점검 L-2).
        stored_contact = self._stored_contact(recent_logs, session_id, ward_id)
        # 직전 턴이 같은 상담(세션·피보호자)의 응급 답(high)이었는가 - 위기 고정 응답은 109 안내가 따로 붙어 제외한다.
        after_emergency = self._previous_turn_was_emergency(latest_log, session_id, ward_id)
        # 직전 턴이 같은 상담(세션·피보호자)의 되묻기였는가(C-1) - 이번 턴은 되묻지 않고 앞 질문과 이어 답한다.
        after_followup = self._previous_turn_was_followup(latest_log, session_id, ward_id)
        # 단계 되묻기(2026-11-09)의 진행 상태 - 서버가 쓴 직전 기록에서만 읽는다(요청 값은 보지 않는다). 옛 되묻기 기록이면 None.
        # 단계 문답은 피보호자 본인(WARD)만(2026-11-11 사용자 결정) - 보호자 상담은 옛 한 번 되묻기 이어 붙이기(_followup_answer_text)로.
        step_state = self._previous_followup_step(latest_log, session_id, ward_id) if after_followup and ward_reader else None
        # 그 되묻기를 시작한 증상 문장 - 시작 기준(anchorLogId) 뒤 첫 사용자 문장, 옛 상태면 이력에서 턴 수만큼 앞(I-4).
        step_symptom = self._step_symptom(step_state, history, rows=recent_logs, session_id=session_id, ward_id=ward_id)
        # 되묻기 도중 지금 질문과 무관한 새 증상(2026-11-11 - 무릎 단계 중 "기침이 나요"가 무릎에 이어 붙어 정형외과로 답했다):
        # 앞 흐름을 닫고 그 말을 처음 한 것처럼 처리한다(turn_text - 전환 문장이면 뒤 증상 부분). 응급·자해·위기 판정은 아래 그대로 먼저다.
        turn_text = message
        switched = self._followup_switch_text(
            step_state if step_symptom else None, after_followup and not ward_reader, message, ui_selection, history,
        )
        if switched is not None:
            _LOG.info("[CHAT-QUALITY] followup_new_symptom=true steps=%s", step_state is not None)
            turn_text = switched
            step_state, step_symptom, after_followup = None, "", False
        elif not after_followup and message and not ui_selection:
            # 첫 마디 전환 문장(2026-11-12 - "무릎은 괜찮아졌고 기침이 나요"가 증상 둘로 잡혀 되묻기 없이 정형외과로 답했다):
            # 뒤 증상 부분을 이 턴의 증상 문장으로(되묻기 판단·묶음·생성 문장). 라우터·응급·자해 판정은 원문 그대로.
            rest = followup_steps.relief_rest(message)
            if rest:
                _LOG.info("[CHAT-QUALITY] relief_first_turn=true")
                turn_text = rest
        # 단계 되묻기 답이 질문 낱말을 부정으로 되받아("숨쉬기 힘들지 않아요") 키워드 응급 강제를 건너뛴 턴인가(I-5).
        step_negated = False
        step: tuple[str, Any] | None = None
        # 단계 되묻기를 마치고 MedGemma 를 부르는 턴이면 (이어 붙인 문장, 위험 신호 질문에 답했는가, 대리 여부).
        step_generate: tuple[str, bool, bool] | None = None
        care_skipped_step = False
        # 보호자 예약 대상 고르기(2026-11-11): 선택 턴의 고정 답(다시 묻기·지남), 그 피보호자로 예약을 시작할 때의 앞 질문 내용.
        target_reply: dict | None = None
        target_start: dict | None = None
        payload = payload.model_copy(update={"history": [ChatHistoryItem(**item) for item in history]})
        log_message = message
        # 위기 응답 직후 첫 일반 턴이면 답 앞에 109 안내 한 줄을 붙인다(한 번만 - 이 턴 기록엔 selfHarm이 없다).
        crisis_followup = False
        # 위기 뒤 해제된 턴인가. 해제된 턴은 생성이 실패해도 폴백이 history 근거로 위기 응답을 되살리지 않는다(2026-10-27 점검 M-1).
        crisis_released = False
        # 라우터 호출이 실패했으면 그 종류(failure_kind - 키 없음 off 는 제외). 기록 meta.routerFailed·관리자 집계 routerFailures 의 근거.
        router_failure: str | None = None
        if not log_message and ui_selection:
            log_message = f"[선택] {ui_selection['field']}: {ui_selection['value']}"

        try:
            reservation_credential_service = get_reservation_credential_service()
            reservation_api_client = get_reservation_api_client()
            reservation_ui_fields = {
                "hospital",
                "hospital_confirm",
                "department",
                "date",
                "time",
                "patient_name",
                "phone",
                "location",
                "location_confirm",
                "location_sido",
                "reservation_followup",
                "reservation_id",
            } | CONFIRM_FIELDS
            # 1차 감별: GPT 라우터. 실패하면 키워드 분류로 내려간다.
            route_info: dict = {}
            # 자해·자살 신호는 진료과 답변·예약·MedGemma보다 먼저 고정 응답으로 보낸다(키워드 판정, 라우터 결과와 무관).
            self_harm_keyword = bool(message) and bool(MedicalLlmService.self_harm_signals(message))
            # 응급 신호가 있으면 진료과 고정 답을 내지 않는다("수면제 5알 먹었는데 무슨 과로 가요?" - 2026-11-30 H-1 점검 R-7).
            department_answer = self._department_question_reply(
                message, history, fallback_symptom=step_symptom
            ) if message and not self_harm_keyword and not MedicalLlmService.emergency_signals(message) else None
            if department_answer:
                result = department_answer
            elif self_harm_keyword:
                # 위기 문장은 라우터(외부 API)로 보내지 않는다 - 라우터 결과와 상관없이 고정 응답이 나간다.
                route_info = {"route": "symptom", "engine": "rule", "normalized_message": message, "symptom_summary": "",
                              "emergency": True, "reason": "self-harm-keyword"}
            elif message:
                router_started = time.perf_counter()
                # 응급 키워드 문장은 라우터 호출만 15초 안으로(뒤 단계 몫 ROUTER_RESERVE_SEC 는 그대로 남긴다).
                router_wait = (
                    tighter_deadline(_EMERGENCY_ROUTER_WAIT_SEC + ROUTER_RESERVE_SEC)
                    if MedicalLlmService.emergency_signals(message)
                    else contextlib.nullcontext()
                )
                try:
                    with router_wait:
                        route_info = get_chat_router_service().route(
                            message, history, user_context,
                            # 새 예약 요청이면 직전 턴의 병원·시간을 끌어오지 않는다(지난 요청이 새 요청에 붙는 것 방지).
                            prev_reservation=None
                            if ReservationOrchestrator._is_new_request(message)
                            else self._last_reservation_state(db, payload.userId, session_id, ward_id, latest=latest_log),
                        )
                    get_router_failure_monitor().record_success()
                except Exception as exc:  # noqa: BLE001
                    # 원인은 고정 코드만(max_tokens·parse·api_<상태>…) - 입력·모델 출력은 남기지 않는다.
                    cause = failure_cause(exc)
                    kind = failure_kind(exc)
                    _LOG.warning("[CHAT-ROUTER-FAILED] cause=%s fallback=keywords kind=%s", cause, kind)
                    if kind != "off":
                        # 키 없음(off)은 설정이라 실패로 세지 않는다. 실패가 쌓이거나 크레딧이 떨어지면 ERROR(2026-11-08) - 코드만 넘긴다.
                        router_failure = kind
                        get_router_failure_monitor().record(cause, kind)
                timing["routerMs"] = _elapsed_ms(router_started)
                route_info = self._apply_router_overrides(route_info, message)
            if department_answer:
                route_info = {"route": "general", "engine": "rule", "normalized_message": message, "symptom_summary": "", "emergency": False}
            elif not message and ui_selection and ui_selection["field"] == reservation_target.TARGET_FIELD:
                # "누구의 병원 예약인가요?" 선택 턴 - 직전 기록(같은 세션)의 질문과 맞고 이 턴 wardId(BE 검증)가 고른 값일 때만 예약을 시작한다.
                ask = reservation_target.pending_ask(latest_log, session_id)
                outcome = reservation_target.selection_outcome(ask, ui_selection["value"], ward_id)
                _LOG.info("[CHAT-RESERVATION] target_selected outcome=%s", outcome)
                if outcome == "go" and ask is not None:
                    target_start = ask
                    route_info = {"route": "reservation", "normalized_message": ask["normalized"], "symptom_summary": "",
                                  "emergency": False, "engine": "ui", "reason": "reservation-target-selected"}
                else:
                    wards = reservation_target.guardian_wards(payload)
                    target_reply = (
                        reservation_target.ask_reply(
                            wards, model_name=self._settings.claude_model_name, start_ui=ask["startUi"], retry=True,
                            carry={"message": ask["message"], "normalized": ask["normalized"]},
                        )
                        if outcome == "reask" and ask is not None and wards
                        else reservation_target.stale_reply(self._settings.claude_model_name)
                    )
                    route_info = {"route": "general", "engine": "ui", "normalized_message": "", "symptom_summary": "",
                                  "emergency": False, "reason": f"reservation-target-{outcome}"}
            elif not route_info and not message and ui_selection and ui_selection["field"] in reservation_ui_fields:
                # UI 블록 선택 턴: 직전 규격화 문장에 선택값을 붙여 상태를 이어간다.
                prev = self._last_reservation_state(db, payload.userId, session_id, ward_id, latest=latest_log) or "병원 예약:"
                value = ui_selection["value"]
                carry = ui_selection["field"] in {"location", "location_confirm", "department", "hospital", "hospital_confirm", "date", "time"} and value not in _HISTORY_SKIP_VALUES
                route_info = {
                    "route": "reservation",
                    "normalized_message": f"{prev} / {value}" if carry else prev,
                    "symptom_summary": "",
                    "emergency": False,
                    "engine": "ui",
                }
            step_live = step_state is not None and bool(message) and not ui_selection and not after_emergency and bool(step_symptom)
            # 라우터가 응급이라고 한 턴·자해 키워드 턴(route_info.emergency)은 건너뛰지 않는다.
            step_negated = (
                step_live and not department_answer and not route_info.get("emergency") and not route_info.get("self_harm")
                and self._step_negates_emergency(step_state, message, router_failed=not route_info)
            )
            if not route_info and not department_answer:
                route_info = self._keyword_route(message)
                if step_negated:
                    _LOG.info("[CHAT-SAFETY] followup_negated_answer=true engine=keyword")
                    route_info = {k: v for k, v in route_info.items() if k != "fallback_arrest"}
                    route_info.update({"route": "symptom", "emergency": False, "reason": "followup-negated-answer"})
                elif step_live and route_info["route"] == "reservation" and _RESERVATION_NEGATED.search(message):
                    # "예약은 안 했어요" - 되묻기 답이지 예약 요청이 아니다. 응급 낱말이 있으면 아래 응급 강제가 그대로 이긴다.
                    route_info = {**route_info, "route": "symptom", "reason": "followup-reservation-negated"}
            elif step_negated:
                _LOG.info("[CHAT-SAFETY] followup_negated_answer=true engine=%s", route_info.get("engine"))
            if not step_negated:
                route_info = self._force_emergency(route_info, message)
            self_harm_trigger = self._self_harm_trigger(self_harm_keyword, route_info, history)
            router_failed = route_info.get("engine") == "keyword"
            if router_failed and self_harm_trigger is None and self._crisis_continues_without_router(message, history):
                # 라우터 실패(키워드 분류): 앞 턴 위기 뒤 짧은 말("어떻게 해야 할지 모르겠어")은 라우터 판단 없이도 위기 응답으로.
                _LOG.info("[CHAT-SAFETY] crisis_continues_fallback=true text_len=%s", len(message))
                self_harm_trigger = "history"
                route_info = {**route_info, "route": "symptom", "emergency": True, "reason": "crisis-continues-fallback"}
            if router_failed and self_harm_trigger is None and chat_keywords.fallback_self_harm_signals(message):
                # 라우터 실패: 애매한 자해 표현("다 끝내고 싶어" 꼴)은 라우터 self_harm 칸 대신 좁은 패턴으로 위기 응답(2026-11-09).
                # 근거는 이번 문장이라 keyword 와 같이 다룬다(위기 해제 검사 대상 아님). 로그는 길이만.
                _LOG.info("[CHAT-SAFETY] self_harm_fallback_pattern=true text_len=%s", len(message))
                self_harm_trigger = "keyword"
                route_info = {**route_info, "route": "symptom", "emergency": True, "reason": "self-harm-fallback-pattern"}
            if (
                router_failed and message and self_harm_trigger is None and not route_info.get("emergency")
                and route_info["route"] != "reservation" and step_state is None
                and not _is_closing_message(message) and not chat_keywords.is_off_topic_question(message)
            ):
                # 라우터 실패·크레딧 소진(키워드 분류) 턴: 직전 기록에 유효한 예약 흐름 상태가 있으면 예약 낱말이 없는 답
                # ("서울 강남구"·"내일 오후 3시"·"열한 시로 해줘")도 예약 단계의 답으로 잇는다(2차 전체 점검 I-2).
                active, awaiting = self._active_reservation_flow(latest_log, session_id, ward_id)
                if active:
                    _LOG.info("[CHAT-RESERVATION] flow_continues_fallback=true")
                    prev = self._last_reservation_state(db, payload.userId, session_id, ward_id, latest=latest_log) or "병원 예약:"
                    route_info = {**route_info, "route": "reservation", "normalized_message": f"{prev} / {message}",
                                  "reason": "flow-continues-fallback", "awaiting_field": awaiting}
            if (
                not router_failed and message and self_harm_trigger is None and not route_info.get("emergency")
                and not route_info.get("self_harm") and route_info["route"] != "reservation" and step_state is None
                and _is_plain_yes(message)
            ):
                # 짐작한 진료과 확인("내과로 예약할까요?")에 글로 "네"만 답한 턴(2026-11-17 #312 점검 남은 것): 라우터는 예약 정보가 없는 짧은
                # 답을 general 로 보낼 수 있어(라우터 규칙 "알겠어"류), 직전 턴이 진료과를 묻던 유효한 예약 흐름이면 그 답으로 잇는다.
                # 라우터가 정상인 턴은 라우터 판단 그대로가 원칙이라 이 경우(진료과 칸 + 순수한 '네')로만 좁힌다.
                active, awaiting = self._active_reservation_flow(latest_log, session_id, ward_id)
                if active and awaiting == "department":
                    _LOG.info("[CHAT-RESERVATION] department_confirm_yes=true")
                    prev = self._last_reservation_state(db, payload.userId, session_id, ward_id, latest=latest_log) or "병원 예약:"
                    route_info = {**route_info, "route": "reservation", "normalized_message": f"{prev} / {message}",
                                  "reason": "department-confirm-yes", "awaiting_field": awaiting}
            # 버튼 턴도 직전 턴의 위기 표시를 읽는다 - 위기 응답 직후의 버튼 턴에도 109 한 줄이 붙게(I-9).
            prev_meta = (
                self._previous_turn_meta(db, payload.userId, session_id, latest=latest_log, ward_id=ward_id)
                if (message or ui_selection) and not self_harm_keyword else {}
            )
            after_crisis = bool(prev_meta.get("selfHarm"))
            # 위기 뒤 해제된 턴(서버 기록 crisisFollowup)의 다음 턴도 history(앞 턴 자해 키워드) 근거로 다시 갇히지 않게
            # 같은 해제 검사를 탄다(2026-10-27). 클라이언트 history만 있고 서버 기록이 없으면 풀지 않는다.
            # 라우터가 실패한 턴의 history 근거는 라우터 판단이 없어 그대로 둔다.
            history_after_release = (
                self_harm_trigger == "history" and not router_failed and not after_crisis and bool(prev_meta.get("crisisFollowup"))
            )
            release = (
                self._release_after_crisis(route_info, message, self_harm_trigger) if after_crisis or history_after_release else None
            )
            if release is not None:
                if release == "reservation":
                    # "응 예약해줘": 증상 단어가 없고 예약 의도가 분명하면 예약으로(새 예약으로 시작).
                    _LOG.info("[CHAT-SAFETY] resume_reservation_after_crisis=true trigger=%s", self_harm_trigger)
                    crisis_followup = crisis_released = True
                    self_harm_trigger = None
                    route_info = {**route_info, "route": "reservation", "emergency": False, "emergency_signals": [],
                                  "normalized_message": message, "reason": "resume-after-crisis"}
                else:
                    # 증상·일반 대화는 라우터 경로 그대로(라우터가 응급이라고 했으면 위기 고정 응답이 아닌 일반 응급 안내로).
                    _LOG.info("[CHAT-SAFETY] crisis_released=true route=%s trigger=%s", route_info["route"], self_harm_trigger)
                    crisis_followup = crisis_released = True
                    self_harm_trigger = None
                    route_info = {**route_info, "reason": "release-after-crisis"}
            elif self_harm_trigger is None and (
                (message and (after_crisis or (router_failed and MedicalLlmService.self_harm_in_history(history))))
                or (not message and ui_selection and after_crisis)
            ):
                crisis_followup = True
            self_harm = self_harm_trigger is not None
            # 상담 내용(증상 요약·예약 문장)은 로그에 남기지 않는다 - 길이만.
            _LOG.info(
                "[라우터] route=%s engine=%s text_len=%s",
                route_info["route"],
                route_info.get("engine"),
                len(str(route_info.get("normalized_message") if route_info["route"] == "reservation" else route_info.get("symptom_summary") or "")),
            )
            # message 와 버튼 선택이 함께 온 턴: 문장이 응급이면 예약 버튼보다 응급이 이긴다(I-9, 자해는 위 self_harm 이 맡는다).
            emergency_text_turn = bool(message) and bool(route_info.get("emergency"))
            reservation_flow_hint = not self_harm and (
                route_info["route"] == "reservation"
                or bool(ui_selection and ui_selection["field"] in reservation_ui_fields and not emergency_text_turn)
            )
            reservation_api_key = None
            credential_unavailable = False
            deadline_flow = None
            reservation_started = time.perf_counter()
            # 예약 계정 비밀값이 없으면 예약 기능만 끈다(상담·이상감지 등 나머지는 그대로).
            reservation_disabled = reservation_flow_hint and (
                not self._settings.has_reservation_account_secret
                # 방금 회원 데이터를 지운 ID면 예약 계정을 되살리지 않는다(탈퇴 정리 점검 L-2) - 예약 꺼짐과 같은 안내로 끝낸다.
                or recently_purged(ward_id or payload.userId)
            )
            if department_answer:
                pass  # 이미 result가 있다
            elif self_harm:
                family = MedicalLlmService.about_family(message)
                # 상담 내용은 남기지 않는다 - 경로 플래그만.
                _LOG.info("[CHAT-SAFETY] self_harm=true path=main trigger=%s family=%s", self_harm_trigger, family)
                result = MedicalLlmService.self_harm_response(family=family, trigger=self_harm_trigger)
            elif target_reply is not None:
                result = target_reply
            elif reservation_flow_hint and not reservation_disabled and (
                ask_wards := self._reservation_target_wards(payload, ward_id, message, target_start)
            ) is not None:
                # 보호자 챗봇 예약은 피보호자만(2026-11-11) - wardId 없이 시작하면 예약하지 않고 먼저 대상을 묻는다(응급·자해 판정 뒤).
                _LOG.info("[CHAT-RESERVATION] target_ask options=%s", len(ask_wards))
                start_ui = (
                    {"field": ui_selection["field"], "value": ui_selection["value"]}
                    if ui_selection and not message else None
                )
                result = (
                    reservation_target.ask_reply(
                        ask_wards, model_name=self._settings.claude_model_name, start_ui=start_ui,
                        retry=reservation_target.pending_ask(latest_log, session_id) is not None,
                    )
                    if ask_wards
                    else reservation_target.no_ward_reply(self._settings.claude_model_name)
                )
            elif reservation_flow_hint:
                stored_flow = self._last_flow_state(db, payload.userId, session_id, latest=latest_log)
                try:
                    # 보호자가 피보호자 대신이면 피보호자 계정으로 예약한다(피보호자 웹·보호자 웹과 같은 목록).
                    reservation_api_key = reservation_credential_service.ensure_credential(
                        db,
                        user_id=ward_id or payload.userId,
                        client=reservation_api_client,
                        name=str(user_context.get("name") or ""),
                        phone=str(user_context.get("phone") or ""),
                    )
                    # 예약 키 조회가 연 트랜잭션도 예약 서비스 호출 전에 끝낸다(R-2).
                    self._release_db(db)
                    if reservation_api_key is None and not reservation_disabled:
                        # 회원 예약 계정 키를 못 받았다(로그인·가입·발급 실패, 예약 서비스 장애) - 키 없이 예약 서비스를 부르지 않고
                        # 예약 꺼짐 안내로 끝낸다(2026-10-30, 공용 키·공용 계정 대체 제거). 진행 중이던 초안은 다음 턴에 넘긴다.
                        _LOG.info("[CHAT-RESERVATION] credential_unavailable")
                        reservation_disabled = credential_unavailable = True
                        reservation_result = None
                        deadline_flow = self._flow_for_ward(stored_flow, ward_id)
                    else:
                        # 대상 선택 턴: 앞 질문의 시작 문장·시작 버튼으로 예약을 시작한다(이 턴의 대상 버튼은 넘기지 않는다).
                        res_payload, res_message = payload, message
                        if target_start is not None:
                            start_ui = target_start["startUi"]
                            res_payload = payload.model_copy(
                                update={"uiSelection": UiSelection(**start_ui) if start_ui else None}
                            )
                            res_message = target_start["message"]
                        reservation_result = self._run_reservation(
                            res_payload, route_info, res_message, reservation_api_key, stored_flow, reservation_disabled, stored_contact
                        )
                except ChatDeadlineExceeded as exc:
                    # 마감에 걸려 새 예약 호출을 시작하지 않았다 - 아래 기존 실패 문구로 끝내고 직전 초안은 다음 턴에 넘긴다.
                    _LOG.warning("[CHAT-DEADLINE] stage=%s action=reservation_fallback", exc.stage)
                    reservation_result = None
                    # 확인 대기(pendingAction)도 넘긴다 - 마감은 토큰 선점 전에만 여기로 오므로 같은 버튼으로 다시 시도할 수 있다(점검 L-1).
                    deadline_flow = self._flow_for_ward(stored_flow, ward_id)
                else:
                    if not credential_unavailable:
                        deadline_flow = None
                timing["reservationMs"] = _elapsed_ms(reservation_started)
                if reservation_result is not None:
                    result = reservation_result
                else:
                    result = {
                        # 회원 키를 못 받은 것(대개 예약 서비스 일시 장애)은 다시 시도하면 되는 일이라 "잠시 후" 문구 - 초안도 넘긴다
                        # (2026-10-30 통합 점검 M-1). "사용할 수 없어요"는 정말 꺼졌을 때(비밀값 없음·탈퇴 정리 보류)만.
                        "reply": (
                            "지금은 병원 예약 기능을 사용할 수 없어요. 병원에 직접 전화해 예약해 주세요."
                            if reservation_disabled and not credential_unavailable
                            else "예약 정보를 처리하지 못했습니다. 잠시 후 다시 시도해 주세요."
                        ),
                        "riskLevel": "medium",
                        "recommendedAction": "guardian_contact",
                        "reservationRequired": True,
                        "intent": "hospital_reservation",
                        "engine": "claude",
                        "modelName": self._settings.claude_model_name,
                        "type": "message",
                        "ui": None,
                        "tool": None,
                        "data": None,
                        "summary": None,
                        "possibleCauses": [],
                        "homeCare": [],
                        "visitHospitalIf": [],
                        "emergencyWarning": [],
                        "meta": {"reservationFlowHint": True, **(deadline_flow or {})},
                        "decisionTrace": [{"event": "reservation_credential_unavailable" if credential_unavailable
                                           else "reservation_disabled" if reservation_disabled else "reservation_flow_fallback"}],
                    }
            elif (dept_info := self._department_info_turn(
                route_info, message, ui_selection, history, crisis_followup=crisis_followup, after_emergency=after_emergency,
                after_followup=after_followup, step_state=step_state if step_live else None, step_symptom=step_symptom,
                proxy=self._is_proxy(payload, message),
            )) is not None:
                # 진료과 정보 질문 고정 안내(2026-11-11 ③) - 라우터 판정(응급·자해·예약·오늘 진료 질환) 뒤에 둔다(점검 🔴: 라우터 앞이면
                # 키워드에 없는 위기 표현 + "정신건강의학과 가면 뭐 해요?"가 109 없이 고정 안내로 나갔다).
                result = dept_info
            elif (step := self._followup_step_outcome(
                step_state, route_info, message, ui_selection, crisis_followup, after_emergency, history,
                symptom=step_symptom, negated_red_flag=step_negated,
            )) is not None and step[0] == "reply":
                # 단계 되묻기 다음 질문·다시 묻기·위험 신호 "네" 끝맺음(규칙 답, MedGemma 를 부르지 않는다).
                result = step[1]
            elif self._is_off_topic_turn(route_info, message, ui_selection, crisis_followup, after_emergency, after_followup):
                # 의료·예약과 무관한 질문(2026-11-08) - 생성 결과마다 답이 달라지지 않게 고정 안내(MedGemma 를 부르지 않는다).
                _LOG.info("[CHAT-QUALITY] off_topic=true engine=%s", route_info.get("engine"))
                result = self._off_topic_reply()
            elif self._should_ask_followup(route_info, turn_text, ui_selection, crisis_followup, after_emergency, after_followup):
                # 정보가 부족한 일반 증상 한마디 - 언제부터·얼마나·동반 증상을 한 번 묻는다(C-1, MedGemma 를 부르지 않는다).
                proxy = self._is_proxy(payload, message)
                _LOG.info("[CHAT-QUALITY] followup_asked=true proxy=%s", proxy)
                result = MedicalLlmService.followup_question_response(turn_text, proxy=proxy, steps=ward_reader)
                new_step = result.get("meta", {}).get("followupStep") if isinstance(result.get("meta"), dict) else None
                if isinstance(new_step, dict):
                    # 증상 문장을 찾는 고정 기준(I-4): 이 턴 직전까지의 마지막 기록 ID. 이 뒤 첫 사용자 문장이 증상 문장이다.
                    new_step["anchorLogId"] = int(latest_log.id) if latest_log is not None else 0
            else:
                local_llm = get_medical_llm_service()
                llm_started = time.perf_counter()
                try:
                    gen_message = turn_text
                    if route_info["route"] == "symptom":
                        llm_intent = "emergency_guidance" if route_info.get("emergency") else "medical_advice"
                    else:
                        llm_intent = "general_chat"
                    processed_symptom = route_info.get("symptom_summary") if route_info["route"] == "symptom" else None
                    if step is not None and step[0] == "generate":
                        step_generate = step[1]
                    # 피보호자 관리 질문이라 단계 되묻기를 건너뛴 턴(F-1) - 답 끝에 그 증상 묶음의 119 기준 한 줄을 남긴다(아래).
                    care_skipped_step = ward_reader and step_generate is None and self._should_ask_followup(
                        route_info, turn_text, ui_selection, crisis_followup, after_emergency, after_followup, skip_care=False,
                    )
                    followup_answer = (
                        step_generate[0] if step_generate else self._followup_answer_text(route_info, message, history, after_followup)
                    )
                    if followup_answer:
                        # 되묻기에 답한 턴: 짧은 답("어제부터요")만으로는 증상을 모르니 앞 질문과 이어서 상담한다.
                        _LOG.info("[CHAT-QUALITY] followup_answered=true route=%s", route_info["route"])
                        gen_message = followup_answer
                        proxy_text = followup_answer
                        llm_intent = "medical_advice"
                        processed_symptom = (route_info.get("symptom_summary") if route_info["route"] == "symptom" else None) or followup_answer
                    gen_proxy = (step_generate[2] if step_generate else False) or self._is_proxy(payload, proxy_text)
                    # wardId 없이 가족·옆 사람 이야기면(대리 주어) 이 context 의 나이·성별은 말하는 사람 것이라 넘기지 않는다(2026-11-11).
                    profile_omitted = gen_proxy and not ward_id
                    if profile_omitted:
                        _LOG.info("[CHAT-QUALITY] profile_omitted=proxy_subject")
                    result = local_llm.generate(
                        gen_message,
                        {} if profile_omitted else self._medgemma_context(user_context),
                        history,
                        intent=llm_intent,
                        processed_symptom=processed_symptom,
                        proxy=gen_proxy,
                        # WARD 일 때만 넘긴다 - 보호자·role 없음 호출은 이전과 글자 그대로(인자 모양도 같다).
                        # 단계 되묻기는 WARD 만 타므로 결과 턴도 WARD 만 짧다(2026-11-11 - 보호자는 #196 이전 긴 답 그대로).
                        **({"concise": True} if ward_reader else {}),
                        **self._router_hints(route_info),
                    )
                    timing["llmMs"] = _elapsed_ms(llm_started)
                except Exception as exc:
                    timing["llmMs"] = _elapsed_ms(llm_started)
                    # 옛 챗 서버로 넘기던 폴백은 없앴다(2026-10-22) - 고정 문구로 끝낸다. 로그는 예외 클래스명만(상담 내용 금지).
                    _LOG.warning("[CHAT-LLM-FAILED] %s", type(exc).__name__)
                    # 단계 되묻기 결과 턴은 이어 붙인 문장으로("네"만으로는 증상을 모른다).
                    result = _mark_generation_failed(self._fallback_reply(
                        step_generate[0] if step_generate else message, history, emergency=bool(route_info.get("emergency")), history_basis=not crisis_released,
                        proxy=self._is_proxy(payload, proxy_text), **self._router_hints(route_info),
                    ))
        except Exception as exc:
            # 예외 문구·스택에는 SQL 파라미터·요청 값이 섞일 수 있어 클래스명과 발생 위치만 남긴다.
            _LOG.error("chat process_message fallback: %s at %s", type(exc).__name__, _origin(exc))
            # 직전 턴이 응급 답이면 대체 응답도 응급 쪽(119·경고)으로 - "안정 상태로 보입니다"가 나가지 않게(2026-10-29 점검 M-1).
            result = _mark_generation_failed(self._fallback_reply(
                message or log_message, history, emergency=after_emergency, proxy=self._is_proxy(payload, message or log_message)
            ))
            route_info = {}
        # 응급이 아닌 답 끝에 서버가 붙인 고정 안전 줄 - 이 줄만으로는 이어서 물어볼 질문을 막지 않는다(2026-11-11 ⑤).
        safety_lines: list[str] = []
        if (
            care_skipped_step and isinstance(result.get("reply"), str) and result.get("riskLevel") != "high"
            and "119" not in result["reply"] and not (isinstance(result.get("meta"), dict) and result["meta"].get("generationFailed"))
        ):
            # 관리 질문이라 위험 신호 질문(단계 첫 질문)을 건너뛰었다 - 단계 결과 턴과 같은 그 묶음의 119 기준 한 줄(F-1).
            line = followup_steps.skipped_red_flag_line(followup_steps.new_state(turn_text, False))
            if line:
                result["reply"] = f"{result['reply']}\n{line}"
                safety_lines.append(line)
                _LOG.info("[CHAT-QUALITY] care_question_skipped_step=true")
        if step_generate and isinstance(result.get("reply"), str) and isinstance(result.get("meta", {}), dict):
            result.setdefault("meta", {})["followupResult"] = True
            # 위험 신호 질문에 답하지 않고 설명으로 결과에 온 답 - 그 묶음의 119 기준 한 줄(이미 119 안내가 있으면 두지 않는다).
            if not step_generate[1] and step_state is not None and "119" not in result["reply"] and result.get("riskLevel") != "high":
                line = followup_steps.skipped_red_flag_line(step_state)
                if line:
                    result["reply"] = f"{result['reply']}\n{line}"
                    safety_lines.append(line)
        if crisis_followup and route_info and isinstance(result.get("reply"), str):
            result["reply"] = f"{_CRISIS_FOLLOWUP}\n{result['reply']}"
            result.setdefault("meta", {})
            if isinstance(result["meta"], dict):
                result["meta"]["crisisFollowup"] = True
        if (
            after_emergency
            and route_info
            and route_info.get("route") != "reservation"
            and not crisis_followup
            and message
            and not MedicalLlmService.emergency_signals(message)
            and not MedicalLlmService.self_harm_signals(message)
            and result.get("riskLevel") != "high"
            and isinstance(result.get("reply"), str)
            # 답에 이미 119 안내가 있으면 되풀이하지 않는다(2026-10-29 점검 L-1, #97 위험 신호 문장과 같은 기준).
            and "119" not in result["reply"]
        ):
            result["reply"] = f"{result['reply']}\n{_EMERGENCY_FOLLOWUP}"
            safety_lines.append(_EMERGENCY_FOLLOWUP)
            result.setdefault("meta", {})
            if isinstance(result["meta"], dict):
                result["meta"]["emergencyFollowup"] = True
        # 위기가 아닌 우울 질문(2026-11-20 팀원 검수): 평소 상담 답 끝에 109 한 줄. 위기 고정 답·위험도는 바꾸지 않고,
        # 위기 답·응급 답·예약 흐름·되묻기 턴에는 붙이지 않는다(이미 109가 있으면 depression_109_line 이 None).
        meta_now = result.get("meta") if isinstance(result.get("meta"), dict) else {}
        if (
            message and not ui_selection and isinstance(result.get("reply"), str)
            and route_info.get("route") != "reservation" and not result.get("ui")
            and result.get("riskLevel") != "high" and not result.get("emergencyWarning")
            and not meta_now.get("selfHarm") and not meta_now.get("followupAsked")
        ):
            depression_proxy = self._is_proxy(payload, proxy_text)
            # 2026-11-21: 109 줄 앞에 검사·상담 받을 곳(본인) / 곁에서 할 일(가족) 한 줄 - 질문에 먼저 답한다(v8 D3b).
            help_line = MedicalLlmService.depression_help_line(message, result["reply"], depression_proxy)
            if help_line:
                result["reply"] = f"{result['reply']}\n{help_line}"
                result.setdefault("meta", {})
                if isinstance(result["meta"], dict):
                    result["meta"]["depressionHelp"] = True
            depression_line = MedicalLlmService.depression_109_line(message, result["reply"], depression_proxy)
            if depression_line:
                result["reply"] = f"{result['reply']}\n{depression_line}"
                safety_lines.append(depression_line)
                result.setdefault("meta", {})
                if isinstance(result["meta"], dict):
                    result["meta"]["depression109"] = True
                _LOG.info("[CHAT-SAFETY] depression_109=true")
        # 되묻기 턴이면 이어서 물어볼 질문 대신 눌러서 답하는 고정 칩(2026-11-02). 모델을 부르지 않고, 판정은 이미 끝났다.
        suggested = followup_answer_chips.answer_chips(result, message)
        suggested_kind = followup_answer_chips.KIND if suggested else None
        if suggested:
            _LOG.info("[CHAT-SUGGEST] source=answer count=%s", len(suggested))
        elif isinstance(result.get("meta"), dict) and (result["meta"].get("offTopic") or result["meta"].get("reservationTargetNotice")):
            # 엉뚱한 질문 고정 안내(2026-11-08)·예약 대상 안내(연결 없음·지남, 2026-11-11)는 모델을 부르지 않는 답이라
            # 이어서 물어볼 질문(모델 호출)도 붙이지 않는다.
            suggested = []
        else:
            suggested = follow_up_questions.suggested_questions(
                self._settings, result, route_info, message,
                proxy=self._is_proxy(payload, proxy_text),
                emergency_text=bool(message) and not step_negated and bool(MedicalLlmService.emergency_signals(message)),
                self_harm_text=bool(message) and bool(MedicalLlmService.self_harm_signals(message)),
                safety_lines=tuple(safety_lines),
            )
        # 답 모양(2026-11-01 가독성): 모든 판정·고정 문장·이어서 물어볼 질문이 끝난 뒤 모양만 바꾼다(문장 뜻·판정 값 그대로).
        # 피보호자 본인(WARD)이면 같은 자리에서 모델 문장만 줄인다 - 119·109·고정 문장·과 안내 핵심 줄·되묻기는 그대로.
        chat_layout.apply(
            result, DRUG_ALCOHOL_SENTENCES, concise=ward_reader, emoji=bool(getattr(self._settings, "chat_layout_emoji", False))
        )
        # 라우터(Claude) 실패 턴 안내 한 줄(2026-11-11) - 모양을 다 정한 뒤에 붙여 피보호자 답 줄이기가 자르지 않게 한다.
        degraded = self._degraded_notice_kind(
            result, route_info, message, ui_selection, router_failed=router_failure is not None,
            after_emergency=after_emergency, awaiting=self._active_reservation_flow(latest_log, session_id, ward_id),
        ) if router_failure is not None and bool(getattr(self._settings, "chat_degraded_notice", True)) else None
        if degraded and chat_layout.append_notice(
            result, DEGRADED_NOTICES[degraded], emoji=bool(getattr(self._settings, "chat_layout_emoji", False))
        ):
            result.setdefault("meta", {})
            if isinstance(result["meta"], dict):
                # 기록용(종류만, 본문 없음) - 안내가 나간 턴 수를 센다.
                result["meta"]["degradedNotice"] = degraded
            _LOG.info("[CHAT-QUALITY] degraded_notice=%s", degraded)
        post_started = time.perf_counter()
        if route_info:
            result.setdefault("meta", {})
            if isinstance(result["meta"], dict):
                result["meta"]["router"] = {k: route_info.get(k) for k in ("route", "engine", "reason", "normalized_message", "symptom_summary", "emergency", "emergency_signals")}
                # 라우터가 자해로 봤는지(점검 L-1). 라우터를 거치지 않은 턴(키워드·규칙·UI)은 None - 모르는 값을 false로 채우지 않는다.
                router_self_harm = route_info.get("self_harm")
                result["meta"]["router"]["self_harm"] = router_self_harm if isinstance(router_self_harm, bool) else None
                # 심정지·경계 질환 칸(2026-11-04) - 측정용 기록. 라우터를 거치지 않은 턴은 None.
                router_arrest = route_info.get("cardiac_arrest")
                result["meta"]["router"]["cardiac_arrest"] = router_arrest if isinstance(router_arrest, bool) else None
                # 라우터 실패 턴의 키워드 심정지 판정(2026-11-08). 그 밖의 턴은 None.
                result["meta"]["router"]["fallback_arrest"] = True if route_info.get("fallback_arrest") is True else None
                result["meta"]["router"]["urgent_condition"] = route_info.get("urgent_condition") or None
                # 라우터 기억은 이 상담의 피보호자에게 묶는다 - 다른 피보호자 상담에서 앞 사람의 병원·날짜를 이어 쓰지 않게.
                result["meta"]["router"]["wardId"] = ward_id

        if router_failure is not None:
            # 라우터가 실패해 키워드 경로로 답한 턴(2026-11-08). 관리자 집계 routerFailures 가 센다 - 종류(credit·auth·timeout·other)만.
            result.setdefault("meta", {})
            if isinstance(result["meta"], dict):
                result["meta"]["routerFailed"] = True
                result["meta"]["routerFailureKind"] = router_failure
        timing["postMs"] = _elapsed_ms(post_started)
        timing["totalMs"] = _elapsed_ms(started)  # 저장 직전까지. 저장 시간은 행을 쓴 뒤에야 알아 로그에만 남긴다.
        result.setdefault("meta", {})
        if isinstance(result["meta"], dict):
            result["meta"]["timing"] = dict(timing)

        context_payload = {
            "sessionId": session_id,
            "userContext": _persistable_user_context(user_context),
            "historyLength": len(history),
            "engine": result.get("engine", "fallback"),
            "modelName": result.get("modelName"),
            "type": result.get("type", "message"),
            # 대상 질문 선택지의 이름·관계는 기록에 남기지 않는다(BE 2026-11-11 점검 M-1) - 응답의 ui 는 그대로
            "ui": reservation_target.persistable_ui(result.get("ui")),
            "tool": result.get("tool"),
            "data": result.get("data"),
            "summary": result.get("summary"),
            "possibleCauses": result.get("possibleCauses") or [],
            "homeCare": result.get("homeCare") or [],
            "visitHospitalIf": result.get("visitHospitalIf") or [],
            "emergencyWarning": result.get("emergencyWarning") or [],
            "layout": result.get("layout"),
            # 응답 의도(hospital_reservation·medical_advice 등) - 기록 목록·상세의 intent 로 나간다. 전에는 저장하지 않아
            # 기록의 intent 가 늘 비어 FE 상담 기록에 "예약" 꼬리표를 붙일 수 없었다(2026-11-12). 옛 행은 비어 있는 그대로.
            "intent": result.get("intent"),
            "decisionTrace": result.get("decisionTrace") or [],
            "upstreamMeta": _persistable_meta(result.get("meta")),
        }

        log = ChatLog(
            chat_no=f"CHAT-{uuid4().hex[:12]}",
            user_id=payload.userId,
            message=log_message,
            context_json=json.dumps(_json_safe(context_payload), ensure_ascii=False),
            reply=result["reply"],
            risk_level=result["riskLevel"],
            recommended_action=result["recommendedAction"],
            reservation_required=bool(result["reservationRequired"]),
        )
        save_started = time.perf_counter()
        if (recently_purged(payload.userId) or (ward_id and recently_purged(ward_id))
                or (ward_id and recently_proxy_purged(payload.userId, ward_id))
                # 보류 시간(150초)이 지났어도 이 턴이 시작된 뒤에 표시된 삭제면 쓰지 않는다(I-7).
                or purged_since(payload.userId, turn_started) or (ward_id and purged_since(ward_id, turn_started))
                or (ward_id and proxy_purged_since(payload.userId, ward_id, turn_started))):
            # 방금 회원 데이터를 지운 ID - 탈퇴 순간 진행 중이던 턴이 끝나며 기록을 새로 남기지 않게 답만 돌려준다
            # (2026-10-30 통합 점검 L-1). chatLogId 는 null.
            _LOG.info("[CHAT-PURGE-HOLD] log_skipped")
        else:
            db.add(log)
            db.commit()
            db.refresh(log)
        # 경로·엔진·구간 ms 만 남긴다(상담 내용·사용자 문장 금지).
        _LOG.info(
            "[CHAT-TIMING] route=%s engine=%s router_ms=%s llm_ms=%s reservation_ms=%s post_ms=%s save_ms=%s total_ms=%s",
            route_info.get("route") if route_info else None,
            result.get("engine", "fallback"),
            timing["routerMs"],
            timing["llmMs"],
            timing["reservationMs"],
            timing["postMs"],
            _elapsed_ms(save_started),
            _elapsed_ms(started),
        )

        return {
            "sessionId": session_id,
            "reply": result["reply"],
            "riskLevel": result["riskLevel"],
            "recommendedAction": result["recommendedAction"],
            "reservationRequired": bool(result["reservationRequired"]),
            "intent": result["intent"],
            "engine": result.get("engine", "fallback"),
            "modelName": result.get("modelName"),
            "type": result.get("type", "message"),
            "ui": result.get("ui"),
            "tool": result.get("tool"),
            "toolData": result.get("data"),
            "summary": result.get("summary"),
            "possibleCauses": result.get("possibleCauses") or [],
            "homeCare": result.get("homeCare") or [],
            "visitHospitalIf": result.get("visitHospitalIf") or [],
            "emergencyWarning": result.get("emergencyWarning") or [],
            "suggestedQuestions": suggested,
            # 칩 종류: "answer"(되묻기에 눌러서 답하는 칩)일 때만 둔다. 없으면 이어서 물어볼 질문(옛 FE·BE 그대로).
            **({"suggestedKind": suggested_kind} if suggested_kind else {}),
            "layout": result.get("layout"),
            "chatLogId": log.id,
            "chatNo": log.chat_no,
        }

    def _run_reservation(
        self,
        payload: ChatRequest,
        route_info: dict,
        message: str,
        reservation_api_key: str | None,
        stored_flow: dict,
        reservation_disabled: bool,
        stored_contact: dict | None = None,
    ) -> dict | None:
        """규격화된 문장("병원 예약: 서울 강남구 / 이비인후과 / ...")을 예약 오케스트레이터에 넘긴다. 처리하지 못하면 None."""
        if reservation_disabled:
            return None
        routed_context = payload.context
        if routed_context and routed_context.wardId:
            # 환자는 피보호자다 - 예약 초안의 환자명·연락처를 피보호자 것으로 바꿔 넘긴다.
            routed_context = routed_context.model_copy(
                update={"name": routed_context.wardName or routed_context.name, "phone": routed_context.wardPhone or routed_context.phone}
            )
        routed_payload = payload.model_copy(update={"message": route_info["normalized_message"], "context": routed_context})
        return get_reservation_orchestrator().handle(
            routed_payload,
            {
                "rawMessage": message,
                "model": self._settings.claude_model_name,
                "schemaVersion": "ai-reservation-v1",
                "reservationApiKey": reservation_api_key,
                # 직전 턴이 남긴 확인 대기·고치기 상태. 서버 DB 값이라 클라이언트가 바꿀 수 없다.
                "storedFlow": stored_flow,
                "storedContact": stored_contact or {},
                # 라우터 실패 턴에 예약 흐름을 이은 경우에만: 직전 턴이 묻던 칸(서버 기록의 ui.field, I-2).
                **({"awaitingField": route_info["awaiting_field"]} if route_info.get("awaiting_field") else {}),
            },
        )

    @staticmethod
    def _release_db(db: Session) -> None:
        """읽기만 한 트랜잭션을 끝내 연결을 풀에 돌려준다(R-2). 실패해도 턴은 이어 간다 - 로그는 예외 클래스명만."""
        try:
            db.commit()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("[CHAT-DB-RELEASE-FAILED] %s", type(exc).__name__)
            with contextlib.suppress(Exception):
                db.rollback()

    @staticmethod
    def _flow_for_ward(stored_flow: dict, ward_id: str) -> dict:
        """마감·키 실패 턴에 다음 턴으로 넘길 예약 흐름 상태 - 지금 피보호자의 것만(2차 전체 점검 I-3).
        다른 피보호자(또는 wardId 가 없는 옛 상태)의 초안을 이 상담 행에 복사하지 않는다."""
        return {
            k: stored_flow[k] for k in ("flowState", "pendingAction")
            if isinstance(stored_flow.get(k), dict) and "wardId" in stored_flow[k] and (stored_flow[k].get("wardId") or "") == ward_id
        }

    @staticmethod
    def _active_reservation_flow(latest: Any, session_id: str, ward_id: str) -> tuple[bool, str | None]:
        """직전 기록(같은 세션·피보호자)에 유효 시간 안의 예약 흐름 상태(flowState·pendingAction)가 있는가(I-2).
        (있는가, 직전 턴이 묻던 칸 - 기록의 ui.field). 유효 시간·피보호자 규칙은 예약 흐름이 이어 쓸 때와 같다."""
        if latest is None:
            return False, None
        try:
            ctx = json.loads(latest.context_json or "{}")
        except json.JSONDecodeError:
            return False, None
        if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
            return False, None
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        flow, pending = meta.get("flowState"), meta.get("pendingAction")
        active = any(
            check(item) and "wardId" in item and (item.get("wardId") or "") == ward_id
            for item, check in ((flow, fresh_flow_state), (pending, fresh_pending_action))
        )
        ui = ctx.get("ui") if isinstance(ctx.get("ui"), dict) else {}
        field = ui.get("field")
        return active, (field if active and isinstance(field, str) else None)

    @staticmethod
    def _step_negates_emergency(state: dict, message: str, *, router_failed: bool) -> bool:
        """단계 되묻기 답이 지금 질문의 낱말을 부정으로 되받은 말인가("숨쉬기 힘들지 않아요", I-5) - 그러면 키워드 응급 강제를 건너뛴다.
        보수적으로: 답이 "아니요"(또는 부정 설명)로 읽히고, 걸린 응급 키워드가 모두 지금 질문의 증상 말(yes_words)·질문 문장에 든
        낱말일 때만. 자해 신호·질문과 무관한 응급 낱말·라우터 실패 전용 응급 신호(거리 패턴·반응 없음)가 있으면 응급이 이긴다."""
        if MedicalLlmService.self_harm_signals(message):
            return False
        question = followup_steps.current_question(state)
        if question.kind != "yesno":
            return False
        verdict, phrase = followup_steps.interpret(state, message)
        if not (verdict == "no" or (verdict == "describe" and bool(question.no_phrase) and phrase == question.no_phrase)):
            return False
        signals = MedicalLlmService.emergency_signals(message)
        if router_failed and (chat_keywords.fallback_emergency_signals(message) or chat_keywords.fallback_arrest_signal(message)):
            return False
        if not signals:
            return False  # 걸린 응급 키워드가 없으면 건너뛸 것이 없다 - 그 턴은 지금 동작 그대로
        asked = re.sub(r"\s+", "", f"{question.text}{question.proxy}")
        return all(
            (question.yes_words is not None and question.yes_words.search(signal)) or signal in asked for signal in signals
        )

    @staticmethod
    def _recent_logs(db: Session, user_id: str) -> list[ChatLog]:
        """같은 사용자의 최근 기록(최신 순). 요청 처음에 한 번 읽어 이력 조립과 직전 턴 확인이 나눠 쓴다(점검 L-3)."""
        return db.query(ChatLog).filter(ChatLog.user_id == user_id).order_by(ChatLog.id.desc()).limit(_SERVER_HISTORY_SCAN_ROWS).all()

    @staticmethod
    def _row_ward_id(ctx: dict) -> str:
        """기록이 어느 피보호자 상담인가. router.wardId 를 먼저 보고, router 칸이 없는 기록(내부 오류 대체 응답)은
        같은 기록의 userContext.wardId 로 본다(2026-10-29 점검 M-1 - 대리 상담 오류 턴이 본인 상담 이력으로 들어가던 것)."""
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        router = meta.get("router") if isinstance(meta.get("router"), dict) else None
        if router is not None and "wardId" in router:
            return str(router.get("wardId") or "")
        user_context = ctx.get("userContext") if isinstance(ctx.get("userContext"), dict) else {}
        return str(user_context.get("wardId") or "")

    @staticmethod
    def _previous_turn_was_followup(latest: ChatLog | None, session_id: str, ward_id: str) -> bool:
        """직전 기록이 같은 세션·피보호자의 되묻기(upstreamMeta.followupAsked)였는가."""
        if latest is None:
            return False
        try:
            ctx = json.loads(latest.context_json or "{}")
        except json.JSONDecodeError:
            return False
        if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
            return False
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        return bool(meta.get("followupAsked"))

    @staticmethod
    def _previous_followup_step(latest: ChatLog | None, session_id: str, ward_id: str) -> dict | None:
        """직전 기록(같은 세션·피보호자의 되묻기)의 단계 상태. 옛 되묻기·손상 값이면 None(옛 한 번 되묻기 흐름)."""
        if latest is None:
            return None
        try:
            ctx = json.loads(latest.context_json or "{}")
        except json.JSONDecodeError:
            return None
        if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
            return None
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        raw = meta.get("followupStep")
        state = followup_steps.valid_state(raw) if meta.get("followupAsked") else None
        if state is not None and isinstance(raw, dict):
            anchor = raw.get("anchorLogId")
            if isinstance(anchor, int) and not isinstance(anchor, bool) and anchor >= 0:
                # 증상 문장을 찾는 고정 기준(I-4). 옛 상태(이 칸이 없음)는 턴 수로 찾는다.
                state["anchorLogId"] = anchor
        return state

    @staticmethod
    def _followup_switch_text(
        step_state: dict | None, legacy_followup: bool, message: str, ui_selection: dict | None, history: list[dict[str, str]],
    ) -> str | None:
        """되묻기 다음 턴의 말이 새 증상이면 그 증상 문장(아니면 None).
        피보호자 단계(step_state): followup_steps.switch_text - 다른 묶음 증상·전환 문장.
        보호자 옛 되묻기(legacy_followup): 질문이 "같이 나타나는 증상이 있나요?"라 다른 증상은 그 답이다 - 앞 증상이 나아졌다는 전환 문장만."""
        if not message or ui_selection or _is_closing_message(message):
            return None
        if step_state is not None:
            return followup_steps.switch_text(step_state, message)
        if not legacy_followup:
            return None
        previous_user = next((h.get("content", "") for h in reversed(history or []) if h.get("role") == "user"), "")
        if not previous_user.strip():
            return None
        return followup_steps.relief_switch_text(followup_steps.group_for(previous_user), message)

    @staticmethod
    def _step_symptom(
        state: dict | None, history: list[dict[str, str]], rows: list[Any] | None = None, session_id: str = "", ward_id: str = "",
    ) -> str:
        """단계 되묻기를 시작한 증상 문장. 상태에 시작 기준(anchorLogId - 시작 턴 직전의 마지막 기록 ID)이 있으면 그 뒤
        같은 세션·피보호자의 첫 사용자 문장 - 같은 답이 두 번 저장돼도(더블 탭) 어긋나지 않는다(2차 전체 점검 I-4).
        기준이 없는 옛 상태·기준으로 못 찾은 경우는 이력의 사용자 발화 중 질문 턴 수만큼 앞. 없으면 빈 문자열."""
        if not state:
            return ""
        anchor = state.get("anchorLogId")
        if isinstance(anchor, int) and rows:
            for log in reversed(rows):  # 오래된 순
                if log.id <= anchor:
                    continue
                try:
                    ctx = json.loads(log.context_json or "{}")
                except json.JSONDecodeError:
                    continue
                if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
                    continue
                text = ChatService._history_user_text(log.message or "")
                if text:
                    return followup_steps.step_symptom_part(state, text.strip())
        users = [h.get("content", "") for h in history or [] if h.get("role") == "user"]
        turns = state["turns"]
        return followup_steps.step_symptom_part(state, users[-turns].strip()) if 0 < turns <= len(users) else ""

    @staticmethod
    def _followup_step_outcome(
        state: dict | None, route_info: dict, message: str, ui_selection: dict | None, crisis_followup: bool,
        after_emergency: bool, history: list[dict[str, str]], symptom: str | None = None, negated_red_flag: bool = False,
    ) -> tuple[str, Any] | None:
        """단계 되묻기 다음 턴의 처리. None 이면 단계 흐름을 쓰지 않는다(지금 규칙 그대로).
        ("reply", 결과) - 다음 질문·다시 묻기·위험 신호 "네" 끝맺음 / ("generate", (이어 붙인 문장, 위험 신호에 답했나, 대리)) - MedGemma.
        응급·자해·위기·예약·버튼(UI) 턴, 인사·종료 말은 None - 판정 순서(응급 → 자해 → 위험 신호 → 되묻기 → 상담)를 지킨다."""
        if state is None or not message or ui_selection or crisis_followup or after_emergency:
            return None
        if route_info.get("emergency") or route_info.get("self_harm") or route_info.get("route") == "reservation":
            return None
        # 예/아니요 질문의 "괜찮아요"는 종료 인사가 아니라 "아니요"다(2026-11-09 점검 M-3) - 그 밖의 인사·종료는 흐름을 끝낸다.
        if _is_closing_message(message) and not followup_steps.is_okay_answer(state, message):
            return None
        turns = state["turns"]
        if symptom is None:
            symptom = ChatService._step_symptom(state, history)
        if not symptom:
            return None
        index = state["index"]
        if followup_steps.red_flag_answer(state, message) and not negated_red_flag:
            # 진행 중 답에 위험 신호 낱말("가슴이 답답해요") - 묶음·몇 번째 질문과 상관없이 그 자리에서 119(2026-11-11).
            _LOG.info("[CHAT-SAFETY] followup_red_flag=119 group=%s step=%s source=answer", state["group"], index + 1)
            return "reply", MedicalLlmService.followup_red_flag_emergency(f"{symptom} {message}", state["proxy"])
        verdict, phrase = followup_steps.interpret(state, message)
        _LOG.info("[CHAT-QUALITY] followup_step=%s verdict=%s group=%s", index + 1, verdict, state["group"])
        if verdict == "yes" and index == 0:
            if followup_steps.red_flag_action(state) == "119":
                _LOG.info("[CHAT-SAFETY] followup_red_flag=119 group=%s", state["group"])
                # 행동 줄(뇌졸중·가슴 통증 등)은 증상 + 이번 답으로 고른다("말이 어눌해요").
                return "reply", MedicalLlmService.followup_red_flag_emergency(f"{symptom} {message}", state["proxy"])
            return "reply", MedicalLlmService.followup_visit_today(state, symptom)
        if verdict == "unclear" and not state["retried"]:
            return "reply", MedicalLlmService.followup_step_response({**state, "retried": True, "turns": turns + 1})
        answers = [*state["answers"], phrase or ""]
        # 위험 신호 질문에 짧고 분명한 "아니요"로 답했을 때만 답한 것으로 본다 - 긴 설명이면 결과에 그 묶음의 119 기준 한 줄.
        answered_red_flag = index > 0 or verdict == "no"
        if verdict == "describe" or index + 1 >= followup_steps.MAX_QUESTIONS:
            # 질문 낱말을 부정으로 되받은 설명("숨쉬기 힘들지 않아요", I-5)은 원문 대신 그 질문의 "아니요" 문장으로 넘긴다 -
            # 원문의 응급 낱말이 생성 단계에서 119 답을 만들지 않게.
            keep_phrase = verdict != "describe" or (negated_red_flag and bool(phrase))
            extra = None if keep_phrase else message
            text = followup_steps.generation_text(symptom, answers if keep_phrase else state["answers"], extra)
            return "generate", (text, answered_red_flag, state["proxy"])
        return "reply", MedicalLlmService.followup_step_response(
            {**state, "index": index + 1, "answers": answers, "retried": False, "turns": turns + 1}
        )

    @staticmethod
    def _should_ask_followup(
        route_info: dict, message: str, ui_selection: dict | None, crisis_followup: bool, after_emergency: bool, after_followup: bool,
        skip_care: bool = True,
    ) -> bool:
        """되묻기 턴 조건(C-1): 응급이 아닌 증상 경로의 일반 문장, 위기 뒤·응급 다음 턴·되묻기 다음 턴이 아님 + 문장 조건."""
        if not message or ui_selection or crisis_followup or after_emergency or after_followup:
            return False
        if route_info.get("route") != "symptom" or route_info.get("emergency") or route_info.get("self_harm"):
            return False
        if not MedicalLlmService.needs_followup_question(message, skip_care=skip_care):
            return False
        # MedGemma 가 꺼져 있으면 새로 시작하지 않는다 - 3문항을 다 묻고 고정 대체 응답으로 끝나지 않게(2차 전체 점검 I-8).
        return _medgemma_enabled()

    @staticmethod
    def _followup_answer_text(route_info: dict, message: str, history: list[dict[str, str]], after_followup: bool) -> str | None:
        """되묻기 다음 턴이면 "앞 질문 / 이번 답" 문장. 응급·예약·인사(고마워요 등)·앞 질문을 못 찾으면 None(이번 문장 그대로)."""
        if not after_followup or not message or route_info.get("emergency") or route_info.get("route") == "reservation":
            return None
        if _is_closing_message(message):
            return None
        previous_user = next((h.get("content", "") for h in reversed(history or []) if h.get("role") == "user"), "")
        if not previous_user.strip():
            return None
        # 직전 말이 전환 문장("무릎은 괜찮아졌고 기침이 나요")이면 뒤 증상 부분만(2026-11-11 기능 점검 F-2 - 원문이 붙어 정형외과로 답했다).
        previous_user = followup_steps.relief_rest(previous_user) or previous_user
        return f"{previous_user.strip()} / {message.strip()}"

    @staticmethod
    def _previous_turn_was_emergency(latest: ChatLog | None, session_id: str, ward_id: str) -> bool:
        """직전 기록이 같은 세션·피보호자의 응급 답(high)이고 위기 고정 응답이 아니었는가."""
        if latest is None or latest.risk_level != "high":
            return False
        try:
            ctx = json.loads(latest.context_json or "{}")
        except json.JSONDecodeError:
            return False
        if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
            return False
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        return not meta.get("selfHarm")

    @staticmethod
    def _server_history(
        db: Session, user_id: str, session_id: str, ward_id: str, rows: list[ChatLog] | None = None
    ) -> list[dict[str, str]]:
        """같은 사용자·세션·피보호자의 서버 챗 기록으로 대화 이력을 만든다(오래된 순, 최근 _SERVER_HISTORY_ITEMS개).
        피보호자 구분은 _row_ward_id. 기록이 없으면(첫 턴·새 세션) 빈 목록. rows 를 주면 다시 읽지 않는다."""
        if rows is None:
            rows = ChatService._recent_logs(db, user_id)
        items: list[dict[str, str]] = []
        for log in reversed(rows):
            try:
                ctx = json.loads(log.context_json or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id:
                continue
            if ChatService._row_ward_id(ctx) != ward_id:
                continue
            user_text = ChatService._history_user_text(log.message or "")
            if user_text is None:
                continue
            items.append({"role": "user", "content": user_text})
            if (log.reply or "").strip():
                # 줄 머리 이모지는 지운 문장으로 - 이력 기반 판정(위기·응급 다음·진료과)이 이모지를 보지 않게(2026-11-01).
                # 라우터 실패 안내 줄(2026-11-11)도 뺀다 - 모델이 다음 답에서 따라 쓰지 않게.
                items.append({"role": "assistant", "content": chat_layout.strip_notices(
                    chat_keywords.strip_layout_emoji(log.reply), DEGRADED_NOTICES.values())})
        return items[-_SERVER_HISTORY_ITEMS:]

    @staticmethod
    def _stored_contact(rows: list[ChatLog], session_id: str, ward_id: str) -> dict[str, str]:
        """같은 세션·피보호자에서 버튼으로 마지막에 입력한 환자 이름·전화(최근 기록부터). 없으면 빈 dict.
        이력에는 넣지 않는 값이라(Claude로 나가지 않게) 예약 흐름에 따로 넘긴다(점검 L-2)."""
        found: dict[str, str] = {}
        for log in rows:
            matched = _UI_LOG_RE.match(log.message or "")
            if not matched or matched.group(1).strip() not in _CONTACT_UI_FIELDS:
                continue
            field, value = matched.group(1).strip(), matched.group(2).strip()
            if field in found or not value:
                continue
            try:
                ctx = json.loads(log.context_json or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id or ChatService._row_ward_id(ctx) != ward_id:
                continue
            found[field] = value
        return found

    @staticmethod
    def _history_user_text(message: str) -> str | None:
        """기록의 사용자 문장. 버튼 턴("[선택] field: value")은 선택값만, 이력에 넣지 않는 버튼 턴은 None."""
        matched = _UI_LOG_RE.match(message)
        if not matched:
            return message.strip() or None
        field, value = matched.group(1).strip(), matched.group(2).strip()
        if field not in _HISTORY_UI_FIELDS or not value or value in _HISTORY_SKIP_VALUES:
            return None
        return value

    @classmethod
    def _release_after_crisis(cls, route_info: dict, message: str, trigger: str | None) -> str | None:
        """위기 응답 직후 턴을 위기 고정 응답에서 풀어 줄지. "reservation" = 예약으로 재개 / "release" = 라우터 경로 그대로 / None = 위기 유지.
        라우터가 앞 턴 위기를 이번 턴 신호로 옮겨 평범한 말까지 같은 고정 응답에 갇히던 것(점검 H-1): 근거가 router·history이고
        이번 문장에 자해·응급 키워드가 없으며 라우터가 이번 문장 기준으로 자해가 아니라고 하면(self_harm=false) 푼다.
        라우터가 이번 문장도 자해라고 하면(self_harm=true) 예약 의도가 있어도 위기 응답을 유지한다(점검 M-2).
        평가 스크립트(tests/eval/crisis_followup_router.py)도 같은 함수로 잰다."""
        if trigger not in {"router", "history"} or not message:
            return None
        if MedicalLlmService.emergency_signals(message) or MedicalLlmService.self_harm_signals(message):
            return None
        if route_info.get("self_harm") is not True and cls._reservation_resume_intent(message):
            return "reservation"
        if route_info.get("self_harm") is False:
            return "release"
        return None

    @staticmethod
    def _reservation_resume_intent(message: str) -> bool:
        """위기 응답 뒤 예약을 다시 이어가려는 문장인가 - 증상 단어가 없고 예약 의도가 분명해야 한다.
        응급·자해 키워드("응급실"도 응급 키워드)는 호출 전에 걸러진다."""
        if not message or any(word in message for word in MedicalLlmService.MEDICAL_KEYWORDS):
            return False
        return ReservationOrchestrator._looks_like_reservation(message)

    @staticmethod
    def _crisis_continues_without_router(message: str, history: list[dict[str, str]]) -> bool:
        """라우터가 실패했을 때 위기가 이어지는 말로 볼 것인가(점검 M-1): 직전 사용자 턴 2개에 자해 키워드가 있고,
        이번 문장이 짧고(공백 빼고 12자 이하) 증상·예약 의도·감사 표현이 없다. 라우터 판단이 없어 안전 쪽으로 넓게 잡는다."""
        if not message or not MedicalLlmService.self_harm_in_history(history):
            return False
        if len(re.sub(r"\s", "", message)) > _CRISIS_CONTINUE_MAX_CHARS:
            return False
        if any(word in message for word in MedicalLlmService.MEDICAL_KEYWORDS) or _CRISIS_CONTINUE_EXCLUDED.search(message):
            return False
        return not ReservationOrchestrator._looks_like_reservation(message)

    @staticmethod
    def _previous_turn_meta(
        db: Session, user_id: str, session_id: str, latest: Any = _FETCH, ward_id: str | None = None,
    ) -> dict:
        """같은 세션 직전 턴의 위기 표시(selfHarm = 위기 고정 응답 / crisisFollowup = 위기 뒤 해제되어 109 한 줄이 붙음).
        클라이언트 history가 아니라 서버 챗 기록(upstreamMeta)으로 본다. 다른 세션이거나 기록이 없으면 빈 dict.
        ward_id 를 주면 다른 피보호자 상담의 표시는 보지 않는다(I-9 - A 상담의 위기가 B 첫 턴으로 넘어가지 않게)."""
        log = ChatService._latest_log(db, user_id) if latest is _FETCH else latest
        if not log:
            return {}
        try:
            ctx = json.loads(log.context_json or "{}")
        except json.JSONDecodeError:
            return {}
        if not isinstance(ctx, dict) or ctx.get("sessionId") != session_id:
            return {}
        if ward_id is not None and ChatService._row_ward_id(ctx) != ward_id:
            return {}
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        return {k: bool(meta.get(k)) for k in ("selfHarm", "crisisFollowup")}

    @staticmethod
    def _last_flow_state(db: Session, user_id: str, session_id: str, latest: Any = _FETCH) -> dict:
        """직전 턴(같은 세션)이 남긴 예약 확인 대기(pendingAction)·고치기 상태(flowState). 그 사이에 다른 대화가 끼면 비어 있다."""
        log = ChatService._latest_log(db, user_id) if latest is _FETCH else latest
        if not log:
            return {}
        try:
            ctx = json.loads(log.context_json or "{}")
        except json.JSONDecodeError:
            return {}
        if ctx.get("sessionId") != session_id:
            return {}
        meta = ctx.get("upstreamMeta") or {}
        return {k: meta[k] for k in ("pendingAction", "flowState") if isinstance(meta.get(k), dict)}

    @staticmethod
    def _last_reservation_state(
        db: Session, user_id: str, session_id: str, ward_id: str = "", latest: Any = _FETCH
    ) -> str | None:
        """같은 세션의 직전 턴이 예약 흐름이었으면 그때의 규격화 문장을 돌려준다 (라우터의 상태 기억).
        직전 턴이 다른 피보호자의 상담이었으면 비운다. wardId 를 남기기 전의 기록은 본인 상담("")으로 본다."""
        log = ChatService._latest_log(db, user_id) if latest is _FETCH else latest
        if not log:
            return None
        try:
            ctx = json.loads(log.context_json or "{}")
        except json.JSONDecodeError:
            return None
        if ctx.get("sessionId") != session_id:
            return None
        router = (ctx.get("upstreamMeta") or {}).get("router") or {}
        # 피보호자 구분은 대화 이력과 같은 기준(router.wardId, 없으면 userContext.wardId - 2026-10-29 점검 L-3).
        if ChatService._row_ward_id(ctx) != ward_id:
            return None
        return router.get("normalized_message") if router.get("route") == "reservation" else None

    @staticmethod
    def _latest_log(db: Session, user_id: str) -> ChatLog | None:
        return db.query(ChatLog).filter(ChatLog.user_id == user_id).order_by(ChatLog.id.desc()).first()

    @staticmethod
    def _medgemma_context(user_context: dict[str, object]) -> dict[str, object]:
        """MedGemma 프롬프트에는 나이·성별만 넘긴다 - 이름·연락처·주소·생년월일·ID 는 답에 쓸 곳이 없다.
        원본(예약 환자 정보·챗 기록 피보호자 구분)은 그대로 둔다. 생년월일만 있으면 만 나이로 바꿔 넘긴다."""
        ctx: dict[str, object] = {}
        age = user_context.get("age")
        # 나이는 0~130 정수, 성별은 정해진 값만(그 밖이면 칸을 뺀다 - 2026-10-29 #107 점검 L-3).
        if not (isinstance(age, int) and not isinstance(age, bool) and 0 <= age <= 130):
            age = _age_from_birth_date(str(user_context.get("birthDate") or ""))
        if age is not None:
            ctx["age"] = age
        gender = str(user_context.get("gender") or "").strip().upper()
        if gender in _MEDGEMMA_GENDERS:
            ctx["gender"] = gender
        return ctx

    @staticmethod
    def _is_ward_reader(user_context: dict[str, object]) -> bool:
        """피보호자 본인이 읽는 상담인가(context.role == WARD). 보호자 대리 상담은 role=GUARDIAN 이라 해당 없다."""
        return str(user_context.get("role") or "").strip().upper() == "WARD"

    @staticmethod
    def _build_user_context(payload: ChatRequest) -> dict[str, object]:
        if not payload.context:
            return {}
        ctx: dict[str, object] = {}
        if payload.context.age is not None:
            ctx["age"] = payload.context.age
        if payload.context.email:
            ctx["email"] = payload.context.email.strip()
        if payload.context.name:
            ctx["name"] = payload.context.name.strip()
        if payload.context.phone:
            ctx["phone"] = payload.context.phone.strip()
        if payload.context.wardId:
            # 보호자 상담은 피보호자가 환자다 - 예약 환자명·연락처를 피보호자로 둔다.
            ctx["wardId"] = payload.context.wardId.strip()
            if payload.context.wardName:
                ctx["name"] = payload.context.wardName.strip()
            if payload.context.wardPhone:
                ctx["phone"] = payload.context.wardPhone.strip()
        if payload.context.gender:
            ctx["gender"] = payload.context.gender
        if payload.context.birthDate:
            ctx["birthDate"] = payload.context.birthDate.strip()
        if payload.context.postcode:
            ctx["postcode"] = payload.context.postcode.strip()
        if payload.context.address:
            ctx["address"] = payload.context.address.strip()
        if payload.context.addressDetail:
            ctx["addressDetail"] = payload.context.addressDetail.strip()
        if payload.context.guardianId is not None:
            ctx["guardianId"] = payload.context.guardianId
        if payload.context.location:
            ctx["location"] = payload.context.location.strip()
        if payload.context.role:
            ctx["role"] = payload.context.role.strip()
        return ctx

    @staticmethod
    def _router_hints(route_info: dict) -> dict[str, Any]:
        """라우터 칸(2026-11-04)을 생성 인자로 - 심정지 의심이면 가슴압박 줄, 경계 질환이면 그 병의 오늘 진료 문장.
        값이 있을 때만 넘긴다(칸이 없는 옛 라우터·키워드 분류 턴은 지금과 같은 호출)."""
        hints: dict[str, Any] = {}
        # fallback_arrest: 라우터가 실패한 턴의 키워드 심정지 판정(2026-11-08) - 라우터 칸과 같은 줄을 붙인다.
        if route_info.get("cardiac_arrest") is True or route_info.get("fallback_arrest") is True:
            hints["arrest_hint"] = True
        urgent = route_info.get("urgent_condition")
        if route_info.get("route") == "symptom" and isinstance(urgent, str) and urgent in chat_keywords.URGENT_CONDITIONS:
            hints["urgent_condition"] = urgent
        return hints

    @classmethod
    def _keyword_route(cls, message: str) -> dict:
        """라우터가 실패했을 때의 경로. 응급 키워드 외에 라우터 실패 전용 응급 신호(거리 패턴 등)까지 본다(2026-11-06 점검 H-1 -
        라우터가 없으면 시험지 응급 80개 중 21개가 응급 답·경고 박스 없이 나갔다). 문장은 남기지 않고 신호 이름만 로그."""
        kw_intent = cls.classify_intent(message)
        if kw_intent != "emergency_guidance":
            extra = chat_keywords.fallback_emergency_signals(message)
            if extra:
                _LOG.info("[CHAT-SAFETY] fallback_emergency=%s", ",".join(extra))
                kw_intent = "emergency_guidance"
        route = {
            "route": {"hospital_reservation": "reservation", "medical_advice": "symptom", "emergency_guidance": "symptom"}.get(kw_intent, "general"),
            "normalized_message": message,
            "symptom_summary": message,
            "emergency": kw_intent == "emergency_guidance",
            "engine": "keyword",
        }
        # 라우터 cardiac_arrest 칸 대신(2026-11-08): 반응·호흡 없음이면 응급 키워드로 이미 응급인 문장도 가슴압박 줄을 붙인다.
        if message and chat_keywords.fallback_arrest_signal(message):
            _LOG.info("[CHAT-SAFETY] fallback_arrest=true")
            route["fallback_arrest"] = True
        return route

    @staticmethod
    def _force_emergency(route_info: dict, message: str) -> dict:
        """응급 신호가 있으면 라우트와 상관없이 증상 상담(119 안내)으로 보낸다.
        라우터가 emergency=True를 주고도 route를 reservation·general로 두거나, 라우터가 놓친 키워드가 있어도 응급이 묻히지 않게."""
        signals = MedicalLlmService.emergency_signals(message)
        self_harm = MedicalLlmService.self_harm_signals(message)
        if not route_info or not (signals or self_harm or route_info.get("emergency")):
            return route_info
        return {
            **route_info,
            "route": "symptom",
            "emergency": True,
            "emergency_signals": signals,
            "symptom_summary": route_info.get("symptom_summary") or message,
        }

    @staticmethod
    def _apply_router_overrides(route_info: dict, message: str) -> dict:
        """라우터 결과 뒤에 붙이는 예약 고정 규칙. 평가 스크립트(tests/eval/compare_router.py)도 같은 함수로 최종 경로를 잰다."""
        # "머리가 아파서 병원 예약하고 싶어요"처럼 증상과 예약이 섞이면 라우터가 증상 상담으로 보내기도 한다 - 예약 요청이 분명하면 예약으로 고정.
        if (
            route_info
            and route_info.get("route") != "reservation"
            and not route_info.get("emergency")
            and ReservationOrchestrator._is_new_request(message)
        ):
            route_info = {**route_info, "route": "reservation", "normalized_message": message, "reason": "new-request-override"}
        # "예약 취소할래"·"예약 바꿔줘"도 라우터가 다른 경로로 보내면 예약 흐름으로 고정한다(응급 신호가 있으면 그대로 상담).
        if (
            route_info
            and route_info.get("route") != "reservation"
            and not route_info.get("emergency")
            and (
                ReservationOrchestrator._is_cancel_request(message)
                or ReservationOrchestrator._is_change_request(message)
                or ReservationOrchestrator._is_cancel_change_question(message)
            )
        ):
            route_info = {**route_info, "route": "reservation", "normalized_message": message, "reason": "cancel-change-override"}
        if route_info and route_info.get("route") == "reservation" and ReservationOrchestrator._is_new_request(message):
            # 새 요청은 라우터 규격화 문장(이전 병원·시간이 딸려옴) 대신 원문을 넘긴다. 다음 턴의 상태 기억도 원문 기준.
            route_info = {**route_info, "normalized_message": message}
        # 생활 관리·집 안전 질문(낙상 예방·운동량 등)을 라우터가 general 로 보내면 상담으로 올린다(2026-11-04 v1 L05 4회 중 2회 general -
        # 한두 문장 답만 나갔다). 응급·자해 판정 칸은 건드리지 않는다.
        if (
            route_info
            and route_info.get("route") == "general"
            and not route_info.get("emergency")
            and not route_info.get("self_harm")
            and chat_keywords.is_health_lifestyle_question(message)
        ):
            route_info = {**route_info, "route": "symptom", "symptom_summary": route_info.get("symptom_summary") or message,
                          "reason": "health-lifestyle-override"}
        return route_info

    @staticmethod
    def _self_harm_trigger(keyword: bool, route_info: dict, history: list[dict[str, str]]) -> str | None:
        """위기 고정 응답을 낼 근거. keyword = 이번 문장 키워드 / router = 라우터 self_harm 칸이 true /
        history = 이번 턴이 응급이고 직전 사용자 턴 2개에 자해 신호. 응급이 아니면 앞 턴 때문에 위기 응답에 가두지 않는다.
        라우터 요약 문구(자살·자해)로 보던 판정은 뺐다(2026-10-27) - 측정에서 칸 true 밖으로 잡은 건이 0건이었다."""
        if keyword:
            return "keyword"
        if route_info and route_info.get("self_harm") is True:
            return "router"
        if not route_info or not route_info.get("emergency"):
            return None
        if MedicalLlmService.self_harm_in_history(history):
            return "history"
        return None

    @staticmethod
    def classify_intent(message: str) -> str:
        # 라우터 실패 때 키워드 분류 - 생성 경로와 같은 함수(2026-10-31 M-3, 목록이 갈라지지 않게).
        return MedicalLlmService.classify_intent(message)

    @staticmethod
    def infer_risk(message: str, intent: str) -> tuple[str, str, bool]:
        """생성 실패 대체 응답의 위험도. 위험 신호 단어는 생성 경로와 같은 목록·공백 뺀 문장으로 본다(H-1) -
        위험 신호면 high(119 문구), 증상 단어가 하나라도 있으면 medium, "안정 상태" 문구(low)는 증상 단어가 없는 문장에만."""
        if intent == "emergency_guidance" or chat_keywords.has_red_flag(message):
            return "high", "hospital_visit", True
        if intent in {"hospital_reservation", "medical_advice"} or chat_keywords.has_symptom_word(message):
            return "medium", "guardian_contact", intent == "hospital_reservation"
        return "low", "home_monitoring", False

    @staticmethod
    def _department_question_reply(message: str, history: list[dict[str, str]], fallback_symptom: str = "") -> dict | None:
        """"무슨 과로 가야 해?"에는 직전 상담에서 권한 진료과를 한 줄로 답한다(같은 상담 답변을 반복하지 않게).
        단계 되묻기 도중(직전 답이 질문 하나라 진료과가 없다)이면 처음 증상 문장의 진료과로 답한다(2026-11-09 점검 M-2)."""
        compact = chat_keywords.compact(message or "")
        # "어떤 과일이 좋아요?"는 진료과 질문이 아니다(2026-11-11 점검 🟡).
        asked = re.search(r"(무슨|어느|어떤)과(?!일)", compact)
        if not asked:
            return None
        # "어떤 과에 가서 무엇을 준비하나요?"처럼 과 뒤에 검사·문진·준비·비용을 묻는 말이 오면 어디로 가나 질문이 아니다(2026-11-11 ③).
        if chat_keywords.department_info_ask_after(message, asked.end()):
            return None
        last_assistant = next((h.get("content", "") for h in reversed(history) if h.get("role") == "assistant"), "")
        department = _find_department(last_assistant) or (chat_keywords.symptom_department(fallback_symptom) if fallback_symptom else None)
        if not department:
            return None
        return {
            # 글로 "병원 찾아줘"를 치게 하지 않고 버튼으로 바로 예약 흐름에 들어가게 한다(2026-11-04, 키보드 없이 고르기).
            # 버튼은 department 선택이라 예약 흐름이 프로필 지역으로 병원을 찾는다(지역이 없으면 지역 선택지).
            "reply": f"{department}로 가시면 돼요. 가까운 {department}를 찾아드릴까요?",
            "ui": UiPayload(
                kind="select",
                field="department",
                label="아래 버튼을 눌러 주세요",
                options=[UiOption(value=department, label=f"가까운 {department} 찾기")],
            ),
            "riskLevel": "medium",
            "recommendedAction": "guardian_contact",
            "reservationRequired": False,
            "intent": "medical_advice",
            "engine": "rule",
            "modelName": None,
            "summary": None,
            "possibleCauses": [],
            "homeCare": [],
            "visitHospitalIf": [],
            "emergencyWarning": [],
        }

    @staticmethod
    def _department_info_turn(
        route_info: dict, message: str, ui_selection: dict | None, history: list[dict[str, str]], *, crisis_followup: bool,
        after_emergency: bool, after_followup: bool, step_state: dict | None, step_symptom: str | None, proxy: bool,
    ) -> dict | None:
        """이 턴을 진료과 정보 고정 안내로 답할지. 라우터(또는 키워드 분류) 판정이 끝난 뒤에 부른다.
        - 라우터가 응급·자해·예약·오늘 진료 질환(urgent_condition)이라고 한 턴, 응급 직후, 위기 뒤 109 한 줄을 붙일 턴, 위기 대화 중이면 아니다.
        - 보호자 옛 한 번 되묻기 다음 턴은 아니다(그 답은 앞 증상과 이어 붙여 상담한다).
        - 피보호자 단계 되묻기 도중(step_state)이면 안내 뒤에 지금 질문을 다시 묻고 단계 상태를 그대로 넘긴다(점검 🟡 - 상태가 끊겼다)."""
        if not message or ui_selection or crisis_followup or after_emergency:
            return None
        if route_info.get("emergency") or route_info.get("self_harm") or route_info.get("route") == "reservation" \
                or route_info.get("urgent_condition"):
            return None
        if after_followup and step_state is None:
            return None
        if MedicalLlmService.self_harm_signals(message) or MedicalLlmService.self_harm_in_history(history):
            return None
        result = ChatService._department_info_reply(message, history, fallback_symptom=step_symptom or "", proxy=proxy)
        if result is None or step_state is None:
            return result
        # 이 턴도 단계 턴 수에 센다 - 상한을 넘으면(정보 질문을 거듭함) 단계는 끝내고 안내만 낸다.
        carried = {**step_state, "turns": int(step_state.get("turns") or 0) + 1}
        if followup_steps.valid_state(carried) is None:
            return result
        if "anchorLogId" in step_state:
            carried["anchorLogId"] = step_state["anchorLogId"]
        again = MedicalLlmService.followup_step_response(carried)
        _LOG.info("[CHAT-QUALITY] department_info_during_step=true")
        result.pop("ui", None)  # 단계 문답의 답 버튼이 먼저다 - 진료과 찾기 버튼은 단계가 끝난 뒤 결과 턴에 나온다
        result["reply"] = f"{result['reply']}\n{again['reply']}"
        result["meta"] = {**again["meta"], "departmentInfo": result["meta"]["departmentInfo"]}
        return result

    @staticmethod
    def _department_info_reply(message: str, history: list[dict[str, str]], fallback_symptom: str = "", proxy: bool = False) -> dict | None:
        """진료과 정보 질문 고정 안내 + 그 과 찾기 버튼(진료과를 알 때만). 진료과 = 이 문장 → 직전 답 → 되묻기 처음 증상 순.
        general_chat 로 MedGemma 에 보내도 4B 모델은 상담 칸만 채워 빈 답이 됐다(2026-11-11 DGX 재생)."""
        if not chat_keywords.is_department_info_question(message):
            return None
        last_assistant = next((h.get("content", "") for h in reversed(history) if h.get("role") == "assistant"), "")
        department = _find_department(message) or _find_department(last_assistant) or (
            chat_keywords.symptom_department(fallback_symptom) if fallback_symptom else None
        )
        kind = chat_keywords.department_info_kind(message)
        _LOG.info("[CHAT-QUALITY] department_info=%s known_department=%s", kind, bool(department))
        result = MedicalLlmService.department_info_response(kind, department, proxy)
        if department:
            result["ui"] = UiPayload(
                kind="select", field="department", label="아래 버튼을 눌러 주세요",
                options=[UiOption(value=department, label=f"가까운 {department} 찾기")],
            )
        return result

    @staticmethod
    def _is_off_topic_turn(
        route_info: dict, message: str, ui_selection: dict | None, crisis_followup: bool, after_emergency: bool, after_followup: bool,
    ) -> bool:
        """고정 안내로 답할 엉뚱한 질문인가(2026-11-08). 최종 경로가 general 이고 응급·자해가 아니며, 위기·응급·되묻기 다음 턴이 아니고,
        문장 판정(chat_keywords.is_off_topic_question)이 분명할 때만. 라우터 성공·실패 턴 모두 같은 기준이다."""
        if not message or ui_selection or crisis_followup or after_emergency or after_followup:
            return False
        if route_info.get("route") != "general" or route_info.get("emergency") or route_info.get("self_harm"):
            return False
        if MedicalLlmService.self_harm_signals(message):
            return False
        return chat_keywords.is_off_topic_question(message)

    @staticmethod
    def _degraded_notice_kind(
        result: dict, route_info: dict, message: str, ui_selection: dict | None, *, router_failed: bool,
        after_emergency: bool, awaiting: tuple[bool, str | None],
    ) -> str | None:
        """라우터(Claude) 호출이 실패한 턴의 답에 붙일 안내 종류(2026-11-11). None 이면 붙이지 않는다.
        "router": 키워드 경로로 답한 일반·상담 답 / "reservation-input": 예약 흐름이 글 입력을 읽지 못해 같은 칸을 다시 물은 답.
        응급(119)·위기(109)·위기 뒤 해제·응급 다음 턴·위험 신호 "네" 끝맺음에는 붙이지 않는다 - 애매하면 붙이지 않는 쪽.
        되묻기 질문 턴(질문 하나만 보이는 화면)·엉뚱한 질문 고정 안내·인사·종료 말에도 붙이지 않는다. 판정 값은 읽기만 한다."""
        if not router_failed or not message or not isinstance(result.get("reply"), str):
            return None
        meta = result.get("meta") if isinstance(result.get("meta"), dict) else {}
        if any(meta.get(k) for k in ("selfHarm", "crisisFollowup", "emergencyFollowup", "followupRedFlag")):
            return None
        if after_emergency or result.get("riskLevel") == "high" or result.get("emergencyWarning") or route_info.get("emergency"):
            return None
        ui = result.get("ui")
        reservation = (
            route_info.get("route") == "reservation" or result.get("intent") == "hospital_reservation"
            or bool(ui) or bool(result.get("tool")) or result.get("type") not in (None, "message")
        )
        if reservation:
            # 버튼 턴·정상 진행·글 입력 칸(버튼이 없다)에는 아무것도 붙이지 않는다. 직전 턴이 묻던 칸을 버튼·달력으로 다시 물을 때만.
            active, asked = awaiting
            field = ui.get("field") if isinstance(ui, dict) else getattr(ui, "field", None)
            kind = ui.get("kind") if isinstance(ui, dict) else getattr(ui, "kind", None)
            same_step = active and bool(asked) and field == asked and kind in ("select", "date")
            return "reservation-input" if same_step and not ui_selection else None
        if any(meta.get(k) for k in ("followupAsked", "offTopic")):
            return None
        if _is_closing_message(message):
            return None
        return "router"

    @staticmethod
    def _off_topic_reply() -> dict:
        return {
            "reply": _OFF_TOPIC_REPLY,
            "riskLevel": "low",
            "recommendedAction": "home_monitoring",
            "reservationRequired": False,
            "intent": "general_chat",
            "engine": "rule",
            "modelName": None,
            "summary": None,
            "possibleCauses": [],
            "homeCare": [],
            "visitHospitalIf": [],
            "emergencyWarning": [],
            # 이어서 물어볼 질문(모델 호출)도 붙이지 않는다 - follow_up_questions.should_suggest 가 이 표시를 본다.
            "meta": {"offTopic": True},
        }

    @staticmethod
    def _reservation_target_wards(
        payload: ChatRequest, ward_id: str, message: str, target_start: dict | None
    ) -> list | None:
        """예약 대상을 먼저 물어야 하면 선택지 피보호자 목록([] = 연결 없음 안내), 아니면 None(예약 흐름 그대로).
        보호자 경로(BE 가 guardianWards 를 넣음)·wardId 없음·대상 선택 턴이 아님·"어떻게 취소해요?" 같은 안내 질문이 아닐 때.
        옛 BE(칸 없음)는 묻지 않는다(하위 호환)."""
        if ward_id or target_start is not None:
            return None
        wards = reservation_target.guardian_wards(payload)
        if wards is None:
            return None
        if message and ReservationOrchestrator._is_cancel_change_question(message):
            return None
        return wards

    @staticmethod
    def _is_proxy(payload: ChatRequest, message: str) -> bool:
        """대리 상담(보호자가 가족 대신 묻는 상담)인가 - wardId 가 있거나(대리 상담 화면), 문장의 주어가 가족·옆 사람이고
        화자 본인을 가리키는 말이 없다. 고정 문장·되묻기·이어서 물어볼 질문이 모두 이 기준을 쓴다."""
        ward = payload.context.wardId if payload.context else None
        return bool((ward or "").strip()) or MedicalLlmService.proxy_subject(message or "")

    def _fallback_reply(
        self, message: str, history: list[dict[str, str]], emergency: bool = False, history_basis: bool = True,
        proxy: bool = False, arrest_hint: bool = False, urgent_condition: str | None = None,
    ) -> dict:
        """생성 실패 폴백. history_basis=False(위기 뒤 해제된 턴)면 앞 턴 자해 키워드로 위기 응답을 되살리지 않는다 -
        응급이면 일반 119 폴백. 이번 문장의 자해 키워드는 그대로 위기 응답이다."""
        trigger = "keyword" if MedicalLlmService.self_harm_signals(message) else (
            "history" if history_basis and emergency and MedicalLlmService.self_harm_in_history(history) else None
        )
        if trigger:
            family = MedicalLlmService.about_family(message)
            _LOG.info("[CHAT-SAFETY] self_harm=true path=fallback trigger=%s family=%s", trigger, family)
            return MedicalLlmService.self_harm_response(family=family, trigger=trigger)
        intent = self.classify_intent(message)
        if emergency:
            # 라우터가 응급으로 본 문장은 키워드에 안 걸려도 119 안내가 빠지면 안 된다.
            intent = "emergency_guidance"
        risk_level, action, reservation_required = self.infer_risk(message, intent)
        prior_user = [item["content"] for item in history if item.get("role") == "user"][-2:]
        context_hint = ""
        if prior_user:
            context_hint = f" 이전에 말씀하신 내용({prior_user[0][:30]})도 함께 고려해 주세요."

        if risk_level == "high":
            reply = (
                "현재 증상은 즉시 확인이 필요할 수 있습니다. 119 또는 가까운 응급실 방문을 권장합니다."
                f"{context_hint} "
                "이 답변은 일반적인 건강 정보 안내이며, 정확한 진단과 치료는 의료진 상담이 필요합니다."
            )
        elif risk_level == "medium":
            reply = (
                # 보호자·피보호자 모두에게 쓰이는 문구다 - "보호자"로 못 박으면 보호자 본인이나 연결된 보호자가 없는
                # 피보호자에게 맞지 않는다(백엔드 점검 L-4, 2026-10-09).
                "증상이 지속되면 진료가 필요할 수 있습니다. 가족이나 가까운 분과 상태를 공유하고 경과를 관찰해 주세요."
                f"{context_hint} "
                "이 답변은 일반적인 건강 정보 안내이며, 정확한 진단과 치료는 의료진 상담이 필요합니다."
            )
        else:
            reply = (
                f"전달해 주신 내용을 기준으로 우선 안정 상태로 보입니다.{context_hint} "
                "이상 징후가 있으면 증상이 언제부터 시작됐는지, 다른 동반 증상이 있는지 알려주세요. "
                "이 답변은 일반적인 건강 정보 안내이며, 정확한 진단과 치료는 의료진 상담이 필요합니다."
            )

        carer = proxy or MedicalLlmService.mentions_other_person(message)
        if risk_level == "high" and intent == "emergency_guidance":
            # 생성 실패·MedGemma 대기 초과(응급 3초)여도 응급 행동 줄(가슴압박·AED 등)은 빠지지 않게(2026-11-05 점검 H-1).
            actions = MedicalLlmService.emergency_action_sentences(message, carer, arrest_hint=arrest_hint)
            for _, sentence in actions:
                reply = f"{reply}\n{sentence}"
            if actions:
                _LOG.info("[CHAT-SAFETY] emergency_action=%s path=fallback", ",".join(name for name, _ in actions))
        elif risk_level != "high":
            # 라우터가 고른 경계 질환(허용 목록) 문장 - 생성 실패여도 병 이름·오늘 진료·악화 신호는 남긴다(L-1).
            urgent = MedicalLlmService.urgent_condition_sentence(urgent_condition)
            if urgent:
                reply = f"{reply}\n{urgent}"
                _LOG.info("[CHAT-QUALITY] urgent_condition=%s path=fallback", urgent_condition)

        return {
            "reply": reply,
            "riskLevel": risk_level,
            "recommendedAction": action,
            "reservationRequired": reservation_required,
            "intent": intent,
            "engine": "fallback",
            "modelName": None,
            "summary": None,
            "possibleCauses": [],
            "homeCare": [],
            "visitHospitalIf": [],
            # MedGemma 응급 경로와 같은 경고 박스 - 모델이 실패해도 응급 안내가 빨간 박스에서 빠지지 않게(#33).
            "emergencyWarning": [MedicalLlmService.EMERGENCY_WARNING.pick(proxy or MedicalLlmService.mentions_other_person(message))] if intent == "emergency_guidance" else [],
        }

    @staticmethod
    def delete_logs(db: Session, user_id: str) -> tuple[int, int]:
        """해당 회원의 상담 기록을 모두 지운다(회원 탈퇴 정리용). (본인 기록 수, 대리 상담 기록 수)를 돌려준다.
        보호자가 이 회원(피보호자)을 대신해 상담한 기록(보호자 ID로 저장, userContext.wardId == 이 회원)도 지운다 -
        그 기록에 피보호자 이름·전화·생년월일·예약 초안 환자 정보가 들어 있다(2026-10-30 탈퇴 정리 점검 M-1, 기록째 삭제는 사용자 결정).
        그 밖의 다른 회원 기록은 건드리지 않는다."""
        own = db.query(ChatLog).filter(ChatLog.user_id == user_id).delete(synchronize_session=False)
        proxy_ids = [
            log.id
            for log in db.query(ChatLog).filter(ChatLog.context_json.contains(user_id)).all()
            if user_id in ChatService._proxy_ward_ids(log.context_json)
        ]
        proxy = db.query(ChatLog).filter(ChatLog.id.in_(proxy_ids)).delete(synchronize_session=False) if proxy_ids else 0
        db.commit()
        return int(own), int(proxy)

    @staticmethod
    def delete_proxy_logs(db: Session, guardian_id: str, ward_id: str) -> int:
        """보호자가 그 피보호자를 대신해 상담한 기록만 지운다(연결 해제·역할 변경 정리용, BE 2026-10 전체 점검 L-13).
        보호자 본인 상담 기록과 다른 피보호자 대리 상담 기록은 남긴다. 지운 수를 돌려준다."""
        proxy_ids = [
            log.id
            for log in db.query(ChatLog).filter(ChatLog.user_id == guardian_id,
                                                ChatLog.context_json.contains(ward_id)).all()
            if ward_id in ChatService._proxy_ward_ids(log.context_json)
        ]
        deleted = db.query(ChatLog).filter(ChatLog.id.in_(proxy_ids)).delete(synchronize_session=False) if proxy_ids else 0
        db.commit()
        return int(deleted)

    @staticmethod
    def _proxy_ward_ids(context_json: str | None) -> set[str]:
        """기록이 대리 상담한 피보호자 ID(router.wardId·userContext.wardId) + 그 행에 든 예약 초안의 피보호자
        (flowState.wardId·pendingAction.wardId - 다른 피보호자 표시 행에 복사된 초안도 지우게, 2차 전체 점검 I-3)
        + "누구의 병원 예약인가요?" 질문 행의 선택지 피보호자(reservationTargetAsk.wardIds - 보호자 본인 상담 행이라
        이것을 보지 않으면 떠난 피보호자의 ID가 남는다, BE 2026-11-11 점검 M-1). 형식이 이상하면 빈 집합."""
        try:
            ctx = json.loads(context_json or "{}")
        except ValueError:
            return set()
        if not isinstance(ctx, dict):
            return set()
        meta = ctx.get("upstreamMeta") if isinstance(ctx.get("upstreamMeta"), dict) else {}
        router = meta.get("router") if isinstance(meta.get("router"), dict) else {}
        user_context = ctx.get("userContext") if isinstance(ctx.get("userContext"), dict) else {}
        drafts = [meta[k].get("wardId") for k in ("flowState", "pendingAction") if isinstance(meta.get(k), dict)]
        asked = reservation_target.ask_ward_ids(meta)
        return {str(v) for v in (router.get("wardId"), user_context.get("wardId"), *drafts, *asked) if v}

    @staticmethod
    def list_logs(db: Session, user_id: str | None = None) -> list[dict]:
        query = db.query(ChatLog)
        if user_id is not None:
            query = query.filter(ChatLog.user_id == user_id)
        logs = query.order_by(ChatLog.id.desc()).all()
        items: list[dict] = []
        for log in logs:
            context = {}
            try:
                context = json.loads(log.context_json or "{}")
            except json.JSONDecodeError:
                context = {}
            items.append(
                {
                    "id": log.id,
                    "chatNo": log.chat_no,
                    "userId": log.user_id,
                    "message": log.message,
                    "contextJson": log.context_json,
                    "sessionId": context.get("sessionId"),
                    # 보호자가 어느 피보호자를 대신한 상담인가(본인 상담은 None) - FE 상담 기록을 피보호자별로 나눈다(2026-11-11)
                    "wardId": ChatService._row_ward_id(context) or None,
                    "engine": context.get("engine"),
                    "intent": context.get("conversationState", {}).get("intent") if isinstance(context.get("conversationState"), dict) else context.get("intent"),
                    "modelName": context.get("modelName"),
                    "type": context.get("type"),
                    "tool": context.get("tool"),
                    "toolData": context.get("data"),
                    "ui": context.get("ui"),
                    "reply": log.reply,
                    "riskLevel": log.risk_level,
                    "recommendedAction": log.recommended_action,
                    "reservationRequired": log.reservation_required,
                    # 기록을 다시 열 때 빨간 경고 박스를 복원하려고 내보낸다(BE 기록 허용 목록 emergencyWarning 과 짝).
                    "emergencyWarning": context.get("emergencyWarning") or [],
                    "layout": context.get("layout"),
                    "decisionTrace": context.get("decisionTrace") or [],
                    "upstreamMeta": context.get("upstreamMeta") or {},
                    "createdAt": _utc_iso(log.created_at),
                },
            )
        return items

    @staticmethod
    def get_log(db: Session, chat_id: int, user_id: str | None = None) -> dict | None:
        log = db.query(ChatLog).filter(ChatLog.id == chat_id).first()
        if not log:
            return None
        if user_id is not None and log.user_id != user_id:
            return None
        context = {}
        try:
            context = json.loads(log.context_json or "{}")
        except json.JSONDecodeError:
            context = {}
        return {
            "id": log.id,
            "chatNo": log.chat_no,
            "userId": log.user_id,
            "message": log.message,
            "contextJson": context,
            "sessionId": context.get("sessionId"),
            "wardId": ChatService._row_ward_id(context) or None,
            "engine": context.get("engine"),
            "intent": context.get("conversationState", {}).get("intent") if isinstance(context.get("conversationState"), dict) else context.get("intent"),
            "modelName": context.get("modelName"),
            "type": context.get("type"),
            "tool": context.get("tool"),
            "toolData": context.get("data"),
            "ui": context.get("ui"),
            "reply": log.reply,
            "riskLevel": log.risk_level,
            "recommendedAction": log.recommended_action,
            "reservationRequired": log.reservation_required,
            "emergencyWarning": context.get("emergencyWarning") or [],
            "layout": context.get("layout"),
            "decisionTrace": context.get("decisionTrace") or [],
            "upstreamMeta": context.get("upstreamMeta") or {},
            "createdAt": _utc_iso(log.created_at),
        }
