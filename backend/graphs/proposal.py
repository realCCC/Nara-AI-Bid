"""인터뷰(HITL ⓪) → 핵심 사업·검색 프롬프트 확인(HITL) → SC-001 → HITL ① → SC-002 그래프. Supervisor는 규칙 기반(비어 있는 단계로 분기).

Supervisor → 추천 Worker 서브그래프(필터 → 검색 → 리랭크) → RAG 순위·근거(4단계) → 검증 서브에이전트(5단계, 4단계 순위와 맞춰 보는 자체 점검)
  ─ 통과 → 선택 → 초안
  └ 불통과 → 불통과 내용으로 만든 비평 프롬프트를 들고 4단계로 되돌아가 다시 순위 → 5단계 (최대 2회)
Worker 노드는 backend/agents/에 에이전트별 파일로 둔다. 이 파일은 Supervisor와 그래프 조립만.
"""
from langgraph.graph import END, START, StateGraph

from backend.agents.draft import build_proposal_template, extract_criteria
from backend.agents.interview import interview, prepare_interview, prepare_master, review_master
from backend.agents.rag import rag_recommend
from backend.agents.selection import select_tender
from backend.agents.state import ProposalState
from backend.agents.verify import verify_recommendations
from backend.graphs.recommend import build_recommend_worker
from backend.tools import activity

MAX_ROUTES = 16  # 기본 경로 11회 + (4단계 재순위 + 5단계 재검증) 최대 2회

WORKERS = {
    "prepare_interview": prepare_interview,
    "interview": interview,
    "prepare_master": prepare_master,
    "review_master": review_master,
    "recommend_worker": build_recommend_worker(ProposalState),
    "rag_recommend": rag_recommend,
    "verify_recommendations": verify_recommendations,
    "select_tender": select_tender,
    "extract_criteria": extract_criteria,
    "build_proposal_template": build_proposal_template,
}


def supervisor(state: ProposalState):
    return {"routes": state.get("routes", 0) + 1}


def _go(target: str, reason: str) -> str:
    activity.note("Supervisor", f"→ {'END' if target == END else target} ({reason})", kind="ROUTE")
    return target


def route(state: ProposalState) -> str:  # 규칙 기반: 비어 있는 단계로
    if state.get("routes", 0) > MAX_ROUTES:
        return _go(END, f"경로 한도 {MAX_ROUTES}회 도달")
    if "interview_questions" not in state:
        return _go("prepare_interview", "인터뷰 문항 없음")
    if "prefs" not in state:
        return _go("interview", "담당자 답변 대기 · HITL")
    if "master_draft" not in state:
        return _go("prepare_master", "핵심 사업 후보 없음")
    if "master" not in state["prefs"]:
        return _go("review_master", "핵심 사업 확인 대기 · HITL")
    if "top10" not in state:
        return _go("recommend_worker", "후보 공고 없음 → 필터·검색·리랭크 서브그래프")
    if "recommendations" not in state:
        return _go("rag_recommend", "공고서 근거 순위 없음")
    if not state["recommendations"]:
        return _go(END, "추천할 공고 없음")
    if not state.get("verification"):  # 4단계 재순위가 비워 두면 다시 검증
        return _go("verify_recommendations", "순위 미검증")
    if not state.get("selected_tender_id"):
        if (pending := (state.get("verify_loop") or {}).get("pending")):
            return _go("rag_recommend", f"자체 점검 불통과 → 비평 프롬프트로 재순위 ({pending['attempt']}회차)")
        judged = {"passed": "자체 점검 통과", "failed": "재시도 한도 도달", "skipped": "자체 점검 생략"}.get(
            ((state["verification"].get("judge")) or {}).get("status"), "검증 완료")
        return _go("select_tender", f"{judged} → 담당자 공고 선택 대기 · HITL")
    if "criteria" not in state:
        return _go("extract_criteria", "평가 기준 없음")
    if not state.get("proposal_html"):
        return _go("build_proposal_template", "제안서 초안 없음")
    return _go(END, "모든 단계 완료")


def build_graph(checkpointer=None):
    builder = StateGraph(ProposalState)
    builder.add_node("supervisor", supervisor)
    for name, fn in WORKERS.items():
        builder.add_node(name, fn)
        builder.add_edge(name, "supervisor")  # 작업 후 Supervisor로 복귀
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route, [*WORKERS, END])
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()  # langgraph dev 진입점 (서버가 checkpointer 주입)
