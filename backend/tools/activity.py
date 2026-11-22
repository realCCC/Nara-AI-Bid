"""에이전트 추론 로그: 서버 터미널에 컬러로 출력한다 (시연 영상용 콘솔 화면).

종류(kind): PLAN 실행 계획 · REPLAN 재계획 · ROUTE Supervisor 분기 · TOOL 도구 호출(LLM·RAG·벡터DB·임베딩·리랭크)
           · SIMULATE ToT 순위안 생성·비교 · REFLECT 자체 점검·자기 수정 · GUARD 원문 대조(환각 방지)
           · STEP 단계 결과 · RESULT 최종 결과
서버가 bind·bound로 업체를 묶으면 도구 코드는 note·step만 부른다. 묶인 업체가 없으면(스크립트·테스트) 출력하지 않는다.
level: info 정상 · warn AI 대신 룰·기본값으로 대체 · error 실패
"""
import os
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from threading import Lock

_LOCK = Lock()
_COMPANY: ContextVar[str | None] = ContextVar("activity_company", default=None)

TOOL_STAGES = {"LLM", "RAG", "벡터DB", "임베딩", "리랭크"}
_COLOR = {"PLAN": "\033[1;94m", "REPLAN": "\033[1;94m", "ROUTE": "\033[96m", "TOOL": "\033[90m",
          "SIMULATE": "\033[1;95m", "REFLECT": "\033[1;93m", "GUARD": "\033[1;91m", "STEP": "\033[97m",
          "RESULT": "\033[1;92m"}
PLAN_LEN = 6  # plan()의 단계 수 — 단계 로그에 'n/6'으로 붙여 계획과 실행을 잇는다
SELF_CHECK = 6  # 자체 점검 단계 번호
_LEVEL = {"warn": "\033[33m", "error": "\033[1;91m"}
_DIM, _RESET = "\033[2m", "\033[0m"
_TAG_W = 9  # 태그 칸 너비

if os.name == "nt":
    os.system("")  # Windows 콘솔 ANSI 색상 켜기


def kind_of(stage: str) -> str:
    return "TOOL" if stage in TOOL_STAGES else "STEP"


def at(n: int, stage: str) -> str:
    """계획 단계 번호를 붙인 기능 이름: '4/6 AI 순위'."""
    return f"{n}/{PLAN_LEN} {stage}"


def format_line(company_id: str, stage: str, message: str, level: str = "info", kind: str | None = None,
                color: bool = True) -> str:
    """'16:53:11 C001 PLAN     [단계] 메시지' — 여러 줄 메시지는 태그 칸 뒤로 들여 쓴다."""
    kind = kind or kind_of(stage)
    c = (lambda code, s: f"{code}{s}{_RESET}") if color else (lambda code, s: s)
    head = f"{c(_DIM, datetime.now().strftime('%H:%M:%S') + ' ' + company_id)} {c(_COLOR.get(kind, ''), kind.ljust(_TAG_W))}"
    first, *rest = message.split("\n")
    body = c(_LEVEL[level], f"[{stage}] {first}") if level in _LEVEL else \
        (c(_DIM, f"[{stage}] {first}") if kind == "TOOL" else f"[{stage}] {first}")
    pad = " " * (len(company_id) + 10 + _TAG_W)
    return "\n".join([f"{head}{body}", *(f"{pad}{line}" for line in rest)])


def add(company_id: str, stage: str, message: str, level: str = "info", kind: str | None = None) -> None:
    line = format_line(company_id, stage, message, level, kind)
    with _LOCK:
        try:
            print(line, flush=True)
        except UnicodeEncodeError:  # 콘솔 인코딩이 한글을 못 쓰면 깨지더라도 서버는 계속
            sys.stdout.buffer.write((line + "\n").encode("utf-8", "replace"))
            sys.stdout.flush()


def bind(company_id: str) -> None:
    """이 실행 흐름의 로그를 업체에 묶는다. 그래프 작업 스레드·ContextThreadPoolExecutor에는 컨텍스트로 전달된다."""
    _COMPANY.set(company_id)


def bound(company_id: str, items: Iterable) -> Iterator:
    """스트리밍 응답은 next()마다 다른 컨텍스트에서 돌아서, 다음 값을 꺼내기 직전마다 다시 묶는다."""
    it = iter(items)
    while True:
        bind(company_id)
        try:
            item = next(it)
        except StopIteration:
            return
        yield item


def note(stage: str, message: str, level: str = "info", kind: str | None = None) -> None:
    if company_id := _COMPANY.get():
        add(company_id, stage, message, level, kind)


@contextmanager
def step(stage: str, start: str):
    """기능: 시작 줄과 결과 줄(소요 시간 포함). 도구 호출(TOOL_STAGES): 끝날 때 'Tool Call: 호출 → 결과' 한 줄.
    본문은 done["message"](·done["level"])에 결과를 적는다."""
    t0, done, tool = time.perf_counter(), {}, stage in TOOL_STAGES
    if not tool:
        note(stage, start)
    try:
        yield done
    except Exception as e:
        note(stage, f"{'Tool Call: ' + start + ' → ' if tool else ''}실패: {getattr(e, 'detail', None) or e}", "error")
        raise
    first, *rest = done.get("message", "완료").split("\n")  # 소요 시간은 첫 줄 끝에
    msg = "\n".join([f"{first} ({time.perf_counter() - t0:.1f}초)", *rest])
    note(stage, f"Tool Call: {start} → {msg}" if tool else msg, done.get("level", "info"))


def plan(top_k: int, tot: int, verify_n: int, retry: int) -> str:
    """추천 실행 계획 (Supervisor가 이 순서로 비어 있는 단계를 채운다)."""
    steps = ["자격 필터 — 하드 룰로 참가 불가 공고 제외",
             "하이브리드 검색 — BM25 + dense + 룰 순위 RRF",
             f"리랭크 — cross-encoder로 상위 {top_k}건 선별",
             f"RAG 순위·근거 — 공고서 청크 근거, ToT 순위안 {tot}개 생성" if tot > 1 else "RAG 순위·근거 — 공고서 청크 근거",
             f"검증 서브에이전트 — 상위 {verify_n}건 참가자격 재확인" + (", 순위안 시뮬레이션 후 선택" if tot > 1 else ""),
             f"자체 점검 — 4단계↔5단계 불일치 시 비평 프롬프트로 재순위 (최대 {retry}회)"]
    return f"Planning: {len(steps)}-step plan generated\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))


def node_log(node: str, update) -> tuple[str, str, str, str] | None:
    """추천 그래프 노드 결과 → (기능, 메시지, level, kind). 로그로 남기지 않는 노드는 None.
    ToT 비교·자체 점검(SIMULATE·REFLECT)은 노드 안에서 바로 남긴다."""
    if not isinstance(update, dict):
        return None
    if node == "review_master":
        prefs = update["prefs"]
        master = prefs["master"]
        if not master:
            return "핵심 사업", f"핵심 사업 없이 진행 · 인터뷰 답 {len(prefs['answers'])}개", "warn", "STEP"
        kind = "담당자 수정" if master["edited"] else "자동 작성"
        return "핵심 사업", f"'{master['key']}' 확정 · 검색 프롬프트 {kind} · 인터뷰 답 {len(prefs['answers'])}개", "info", "STEP"
    if node == "filter_and_score":
        f = update["filter_log"]["funnel"]
        return at(1, "자격 필터"), f"공고 {f['total']}건 중 {f['hard_pass']}건 통과", "info", "STEP"
    if node == "search":
        s = update["search"]
        hits = f" · 핵심 사업 일치 {s['master']['hits']}건 우선" if s.get("master") else ""
        if s.get("path") == "semantic":
            return at(2, "공고 검색"), f"의미 검색 완료 (BM25+dense RRF){hits}", "info", "STEP"
        return at(2, "공고 검색"), f"키워드 검색으로 대체{hits} ({s.get('reason') or '사유 없음'})", "warn", "STEP"
    if node == "rerank":
        s, n = update["search"], len(update["top10"])
        if s.get("rerank") == "applied":
            return at(3, "후보 선별"), f"상위 {n}건 선별 · 리랭크 적용", "info", "STEP"
        return at(3, "후보 선별"), f"상위 {n}건 선별 · 리랭크 생략 ({s.get('rerank_reason') or '사유 없음'})", "warn", "STEP"
    if node == "rag_recommend":
        n = len(update["recommendations"])
        if update["rag_status"] == "llm":
            views = [b["perspective"] for b in update.get("rag_branches") or []]
            if views:
                return (at(4, "AI 순위"), f"Tree-of-Thought: 순위안 {len(views)}개 생성 ({' / '.join(views)}) · 각 {n}건",
                        "info", "SIMULATE")
            return at(4, "AI 순위"), f"{n}건 순위·근거 작성", "info", "STEP"
        if update["rag_status"] == "no_candidates":
            return at(4, "AI 순위"), "후보 공고 없음", "warn", "STEP"
        return at(4, "AI 순위"), f"룰 순위로 대체 ({update['rag_status']})", "warn", "STEP"
    if node == "verify_recommendations":
        v = update["verification"]
        if v["status"] == "passed":
            return (at(5, "추천 검증"), f"상위 {v['checked']}건 재평가 · {'순위 조정' if v['changed'] else '순위 유지'}"
                    f" · 자격 의심 {v['flagged']}건", "info", "STEP")
        return at(5, "추천 검증"), f"검증 생략 ({v.get('reason') or '사유 없음'})", "warn", "STEP"
    return None
