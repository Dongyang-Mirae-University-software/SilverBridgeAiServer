from __future__ import annotations

import threading
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.services.companion import reply_service
from app.services.companion.rewrite_counts import RETENTION_DAYS, rewrite_counts, today_kst
from scripts.companion.dev_app import app

KEY = "test-companion-key"
HDR = {"X-API-Key": KEY}


@pytest.fixture
def counts(tmp_path):
    rewrite_counts.reset_engine(f"sqlite:///{tmp_path / 'review.db'}")
    return rewrite_counts


def test_record_and_table_fill_zero(counts):
    d = date(2026, 11, 27)
    counts.record([("followup", "checked"), ("tense", "rewrite")], day=d)
    counts.record([("followup", "checked"), ("vague", "fail"), ("nope", "x"), ("tense", "odd")], day=d)
    row = counts.by_day(d, d)[0]
    assert row == {"day": "2026-11-27", "followup_checked": 2, "tense_rewrite": 1, "tense_keep": 0, "vague_ok": 0, "vague_fail": 1}


def test_concurrent_increments_are_not_lost(counts):
    d = date(2026, 11, 27)

    def worker():
        for _ in range(25):
            counts.record([("followup", "checked")], day=d)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counts.by_day(d, d)[0]["followup_checked"] == 200


def test_rows_older_than_retention_are_purged(counts):
    today = today_kst()
    counts.record([("followup", "checked")], day=today - timedelta(days=RETENTION_DAYS))
    counts.record([("followup", "checked")], day=today - timedelta(days=RETENTION_DAYS - 1))
    assert counts.purge_expired(today) == 1


def test_record_failure_never_raises(counts, monkeypatch):
    def boom():
        raise RuntimeError("db down")
    monkeypatch.setattr(counts, "_sessions", boom)
    counts.record([("followup", "checked")])  # 예외 없이 지나간다 - 대답은 그대로 나가야 한다


def _settings(monkeypatch, **kw):
    s = get_settings()
    for k, v in kw.items():
        monkeypatch.setattr(s, k, v)


def test_followup_fix_counts_each_outcome(counts, monkeypatch):
    _settings(monkeypatch, companion_reply_tense_fix="rewrite", companion_reply_vague_rewrite=False,
              companion_reply_strict=False, companion_reply_similar_ratio=0.65)
    out = reply_service._apply_followup_fixes("이불까지 빨아 놓으셨다니 개운하시겠어요. 잘 말랐나요?", "이따 이불 빨 거야", None)
    assert out != "이불까지 빨아 놓으셨다니 개운하시겠어요. 잘 말랐나요?"  # 고쳐 썼다
    reply_service._apply_followup_fixes("오늘 하루 어떠셨어요?", "오늘은 그냥 집에 있었어", None)  # 고칠 것 없음
    row = counts.by_day(today_kst(), today_kst())[0]
    assert row["followup_checked"] == 2 and row["tense_rewrite"] + row["tense_keep"] == 1 and row["vague_ok"] + row["vague_fail"] == 0


@pytest.fixture
def client(counts):
    settings = get_settings().model_copy(update={"companion_api_key": KEY})
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_endpoint_returns_counts_without_text(client, counts):
    counts.record([("followup", "checked"), ("vague", "ok")])
    r = client.get("/companion/ops/rewrite-counts", headers=HDR)
    assert r.status_code == 200
    days = r.json()["data"]["days"]
    assert days and set(days[-1]) == {"day", "followup_checked", "tense_rewrite", "tense_keep", "vague_ok", "vague_fail"}


def test_endpoint_needs_key_and_valid_range(client):
    assert client.get("/companion/ops/rewrite-counts").status_code in (401, 403)
    assert client.get("/companion/ops/rewrite-counts?from=2026-13-01", headers=HDR).status_code == 422
    assert client.get("/companion/ops/rewrite-counts?from=2026-11-27&to=2026-11-01", headers=HDR).status_code == 422
    assert client.get("/companion/ops/rewrite-counts?from=2026-01-01&to=2026-11-27", headers=HDR).status_code == 422
    assert client.get("/companion/ops/rewrite-counts?from=2026-11-01&to=2026-11-27", headers=HDR).status_code == 200


# 11/27 #364 점검 W-3: 날짜는 서버 시간대가 아니라 KST 로 정한다 (UTC 11/26 15:30 = KST 11/27 00:30)
def test_today_is_kst_date(monkeypatch):
    from datetime import datetime as real_dt, timezone
    from app.services.companion import rewrite_counts as rc

    class FakeDateTime(real_dt):
        @classmethod
        def now(cls, tz=None):
            return real_dt(2026, 11, 26, 15, 30, tzinfo=timezone.utc).astimezone(tz)
    monkeypatch.setattr(rc, "datetime", FakeDateTime)
    assert rc.today_kst() == date(2026, 11, 27)


# 11/27 #364 점검 W-1: sqlite 검수 DB 는 WAL 로 연다 (동시 쓰기 잠금 실패 방지)
def test_sqlite_review_engine_uses_wal(tmp_path):
    from sqlalchemy import text as sql
    from app.database.companion_base import create_review_engine
    eng = create_review_engine(f"sqlite:///{tmp_path / 'w.db'}")
    with eng.connect() as c:
        assert c.execute(sql("PRAGMA journal_mode")).scalar().lower() == "wal"
        assert c.execute(sql("PRAGMA busy_timeout")).scalar() == 5000
        assert c.execute(sql("PRAGMA synchronous")).scalar() == 1  # NORMAL


# 11/27 #365 점검 X-1: 연속 실패 10·100번째에만 ERROR, 성공하면 연속 수가 0으로
def test_write_failure_counter_logs_error_on_10th(caplog):
    import logging
    from app.database.companion_base import WriteFailureCounter
    c = WriteFailureCounter("t")
    with caplog.at_level(logging.ERROR):
        for _ in range(9):
            c.failed()
        assert not [r for r in caplog.records if r.levelno == logging.ERROR]
        c.failed()
        assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
        c.failed()
        assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1
    c.succeeded()
    assert c.total == 11 and c.consecutive == 0


def test_record_failure_is_counted(counts, monkeypatch):
    before = counts.failures.total

    def boom():
        raise RuntimeError("disk full")
    monkeypatch.setattr(counts, "_sessions", boom)
    counts.record([("followup", "checked")])
    assert counts.failures.total == before + 1


# 11/27 #365 점검 X-3: sqlite 가 아닌 엔진에는 PRAGMA 를 걸지 않는다
def test_non_sqlite_engine_gets_no_pragmas(monkeypatch):
    from app.database import companion_base as cb

    class FakeEngine:
        class dialect:
            name = "postgresql"
    monkeypatch.setattr(cb, "create_engine", lambda *a, **k: FakeEngine())

    def no_listener(*a, **k):
        raise AssertionError("PRAGMA listener attached to non-sqlite engine")
    monkeypatch.setattr(cb.event, "listens_for", no_listener)
    assert isinstance(cb.create_review_engine("postgresql://x/y"), FakeEngine)


# 12/01 묶음 점검 Z-8: 표 만들기가 실패해도 엔진은 그대로 두고, 다음 기록 때 표만 다시 만든다
def test_table_creation_retried_without_new_engine(counts, monkeypatch):
    from app.services.companion import rewrite_counts as rc
    engine = counts._engine
    counts._table_ready = False
    real = rc.CompanionBase.metadata.create_all
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("disk full")
        return real(*a, **k)
    monkeypatch.setattr(rc.CompanionBase.metadata, "create_all", flaky)
    counts.record([("followup", "checked")], day=date(2031, 1, 1))  # 실패 - 예외 없이 넘어간다
    counts.record([("followup", "checked")], day=date(2031, 1, 1))  # 표를 다시 만들고 기록
    assert counts._engine is engine and calls["n"] == 2
    assert counts.by_day(date(2031, 1, 1), date(2031, 1, 1))[0]["followup_checked"] == 1
