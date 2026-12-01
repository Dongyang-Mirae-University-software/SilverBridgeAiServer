from __future__ import annotations

from pydantic import BaseModel, Field

# 시간대 (아키텍처 1절 · 명세 1번): 09·12·15·18·21시
TIME_SLOTS = ("09:00", "12:00", "15:00", "18:00", "21:00")


class CompanionStatus(BaseModel):
    """/companion/status 응답 (키 보호 확인용). 경로·키 값은 담지 않는다."""

    enabled: bool
    sessionLimitSec: int
    maxTurns: int
    fusionRule: str
    reviewWriteFailures: int = 0  # 11/27 #365 점검 X-1 - 기동 이후 검수 목록 쓰기 실패 수
    countWriteFailures: int = 0  # 고쳐 쓰기 횟수 기록 실패 수
    followupFixFailures: int = 0  # 12/01 #373 점검 AA-2 - 고쳐 쓰기 규칙에서 예외가 나 원문을 내보낸 수 (기동 이후)
