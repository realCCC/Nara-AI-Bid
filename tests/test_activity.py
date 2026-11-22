"""추론 로그: 터미널 출력·업체 묶기·노드 결과 요약."""
import contextvars

import pytest

from backend.db import vector_store
from backend.tools import activity, llm, retrieval


@pytest.fixture
def logs(monkeypatch):
    """add()가 출력하는 줄 대신 (업체, 기능, 메시지, level, kind)를 모은다."""
    out = []
    monkeypatch.setattr(activity, "add", lambda c, st, m, lv="info", k=None: out.append(
        {"company": c, "stage": st, "message": m, "level": lv, "kind": k or activity.kind_of(st)}))
    return out


def test_line_format_tags_and_indents_multiline():
    line = activity.format_line("C001", "추천 실행", "계획\n1. 필터\n2. 검색", kind="PLAN", color=False)
    first, second, _ = line.split("\n")
    assert " C001 PLAN " in first and first.endswith("[추천 실행] 계획")
    assert second.strip() == "1. 필터" and second.startswith(" " * 10)
    assert "TOOL" in activity.format_line("C001", "LLM", "호출", color=False)
    assert "STEP" in activity.format_line("C001", "자격 필터", "통과", color=False)


def test_add_prints_to_console(capsys):
    activity.add("LOG-A", "AI 순위", "실패", "error", kind="STEP")
    assert "[AI 순위] 실패" in capsys.readouterr().out


def test_note_needs_bound_company_and_follows_context(logs):
    activity.note("LLM", "묶인 업체 없음")  # 스크립트·테스트에서는 남기지 않는다
    ctx = contextvars.copy_context()

    def run():
        activity.bind("LOG-D")
        with activity.step("LLM", "호출 중") as done:
            contextvars.copy_context().run(activity.note, "벡터DB", "조회")  # 작업 스레드로 복사된 컨텍스트
            done["message"] = "응답 완료"

    ctx.run(run)
    assert [e["stage"] for e in logs] == ["벡터DB", "LLM"]  # 도구 호출은 끝날 때 한 줄
    assert logs[1]["message"].startswith("Tool Call: 호출 중 → 응답 완료 (")


def test_non_tool_step_logs_start_and_result(logs):
    def run():
        activity.bind("LOG-D2")
        with activity.step("체크리스트", "작성 시작") as done:
            done["message"] = "6개 작성"

    contextvars.copy_context().run(run)
    assert [e["message"] for e in logs][0] == "작성 시작" and logs[1]["message"].startswith("6개 작성 (")


def test_bound_rebinds_each_next_in_fresh_context():
    def gen():
        yield activity._COMPANY.get()
        yield activity._COMPANY.get()

    it = activity.bound("LOG-E", gen())
    seen = [contextvars.copy_context().run(next, it) for _ in range(2)]  # 스트리밍처럼 매번 새 컨텍스트
    assert seen == ["LOG-E", "LOG-E"]


def test_step_logs_error_and_reraises(logs):
    def run():
        activity.bind("LOG-F")
        with activity.step("RAG", "검색 중"):
            raise ValueError("문제")

    with pytest.raises(ValueError):
        contextvars.copy_context().run(run)
    assert [e for e in logs if e["company"] == "LOG-F"][-1]["level"] == "error"


def test_llm_call_is_logged_with_retry_and_failure(monkeypatch, logs):
    class Fake:
        calls = 0

        def with_structured_output(self, schema):
            return self

        def with_config(self, **kw):
            return self

        def invoke(self, prompt):
            Fake.calls += 1
            if Fake.calls == 1:
                raise RuntimeError("일시 오류")
            return "ok"

    monkeypatch.setattr(llm, "get_llm", lambda: Fake())

    def run():
        activity.bind("LOG-G")
        return llm._invoke(llm.RankResult, "p")

    assert contextvars.copy_context().run(run) == "ok"
    assert [e["level"] for e in logs] == ["warn", "info"] and "Tool Call: 순위·근거 작성" in logs[1]["message"]


def test_vector_db_failure_is_logged_once_per_retry_window(monkeypatch, logs):
    monkeypatch.setattr(vector_store, "_CONN", None)
    monkeypatch.setattr(vector_store, "_ERROR", None)
    monkeypatch.setattr(vector_store.config, "PGVECTOR_DSN", "postgresql://x:x@127.0.0.1:1/x")

    def run():
        activity.bind("LOG-H")
        for _ in range(3):
            with pytest.raises(RuntimeError):
                vector_store.load("1", ["k"])

    contextvars.copy_context().run(run)
    assert len(logs) == 1 and logs[0]["stage"] == "벡터DB" and logs[0]["level"] == "warn"


def test_single_text_embedding_is_not_logged(monkeypatch, logs):
    monkeypatch.setattr(retrieval, "_vectors", lambda texts: texts)

    def run():
        activity.bind("LOG-I")
        retrieval.encode(["검색 문장"])
        retrieval.encode(["청크 1", "청크 2"])

    contextvars.copy_context().run(run)
    assert len(logs) == 1 and "텍스트 2개" in logs[0]["message"]


def test_fallbacks_are_warnings():
    assert activity.node_log("search", {"search": {"path": "keyword_fallback", "reason": "임베딩 미사용"}})[2] == "warn"
    assert activity.node_log("rerank", {"search": {"rerank": "skipped"}, "top10": []})[2] == "warn"
    assert activity.node_log("rag_recommend", {"recommendations": [], "rag_status": "rule_fallback"})[2] == "warn"
    assert activity.node_log("verify_recommendations", {"verification": {"status": "skipped", "reason": "x"}})[2] == "warn"


def test_success_summaries():
    stage, msg, level, _ = activity.node_log("search", {"search": {"path": "semantic", "master": {"key": "축제", "hits": 7}}})
    assert (stage, level) == ("2/6 공고 검색", "info") and "일치 7건" in msg
    assert "1건" in activity.node_log("rag_recommend", {"recommendations": [{}], "rag_status": "llm"})[1]
    assert activity.node_log("supervisor", {}) is None and activity.node_log("search", None) is None


def test_reflection_and_simulation_logs(logs):
    from backend.agents import verify

    def run():
        activity.bind("LOG-J")
        verify._log_simulation([{"perspective": "기본", "fails": 1, "top_fit": 200, "top3": ["가"], "chosen": False},
                                {"perspective": "실적 유사도 우선", "fails": 0, "top_fit": 190, "top3": ["나"], "chosen": True}])
        verify._log_reflection("failed", 0, [{"kind": "자격 누락", "text": "지역제한"}], {"attempt": 1}, None)
        verify._log_reflection("passed", 1, [], None, None)

    contextvars.copy_context().run(run)
    assert [e["kind"] for e in logs] == ["SIMULATE", "REFLECT", "REPLAN", "REFLECT"]
    assert logs[0]["stage"] == "5/6 순위안 선택" and logs[1]["stage"] == "6/6 자체 점검"
    assert "✔ 실적 유사도 우선" in logs[0]["message"] and "[자격 누락] 지역제한" in logs[1]["message"]
    assert "Re-planning: 4~6단계 재실행 (1/" in logs[2]["message"] and "자기 수정 성공" in logs[3]["message"]


def test_supervisor_route_is_logged(logs):
    from backend.graphs.proposal import route

    def run():
        activity.bind("LOG-K")
        return route({"interview_questions": [], "prefs": {"master": None}, "master_draft": {}, "top10": [],
                      "recommendations": [{}], "verification": {}, "selected_tender_id": None})

    assert contextvars.copy_context().run(run) == "verify_recommendations"
    assert logs[0]["kind"] == "ROUTE" and "verify_recommendations" in logs[0]["message"]


def test_guard_log_counts_kept_and_dropped_evidence(logs):
    from backend.agents import rag

    def rec(kept, dropped, added):
        return {"llm": {"reasons": [{}] * kept, "dropped": dropped, "supplemented": added}}

    def run():
        activity.bind("LOG-L")
        rag._log_guard([{"perspective": "기본", "recommendations": [rec(2, 1, 0), rec(1, 0, 1)]}])

    contextvars.copy_context().run(run)
    assert logs[0]["kind"] == "GUARD" and logs[0]["stage"] == "4/6 원문 대조"
    assert "LLM 근거 4개 중 3개 통과 · 1개 기각" in logs[0]["message"] and "룰 근거 1개 보충" in logs[0]["message"]
