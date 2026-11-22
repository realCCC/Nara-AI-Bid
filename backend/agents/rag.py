"""RAG 순위 Worker: 상위 10건 공고서 청크를 읽고 LLM이 순위·근거를 매긴다. 실패하면 룰 순위.
ToT(TOT_BRANCHES>1)면 관점이 다른 순위안을 여러 개 만들어 rag_branches로 넘기고, 5단계 검증이 그중 하나를 고른다."""
import contextvars
from concurrent.futures import ThreadPoolExecutor

from backend import config as settings
from backend.agents.state import ProposalState, tenders
from backend.tools import activity, llm
from backend.tools.evidence import check_evidence_sources
from backend.tools.interview import expand_company, with_note
from backend.tools.pdf import tender_chunks
from backend.tools.retrieval import retrieve_for_company
from backend.tools.rules import rule_reasons, soft_score


def _with_rule(base: dict) -> dict:
    """응답 영역 분리: rule(점수표·룰 근거) / llm(LLM 근거·플래그, 없으면 None)."""
    return {**base, "rule": {"soft_score": base["soft_score"], "score_detail": base.get("score_detail"),
                             "reasons": base["reasons"]}, "llm": None}


def _rerun(state: ProposalState) -> dict:
    """5단계 검증이 불통과면 비평 프롬프트를 소비하고 검증을 다시 받게 한다 (verification 비움)."""
    loop = state.get("verify_loop") or {}
    pending = loop.get("pending")
    if not pending:
        return {}
    return {"verification": {}, "verify_loop": {**loop, "attempt": pending["attempt"], "pending": None,
                                                "critique": pending}}


def rag_recommend(state: ProposalState):
    """4단계 공고서 근거 순위. 5단계에서 불통과되어 돌아오면 불통과 내용이 담긴 비평 프롬프트를 붙여 다시 순위를 매긴다."""
    company, top, by_no_t = state["company_profile"], state["top10"], tenders(state)
    pending = (state.get("verify_loop") or {}).get("pending")
    rerun = _rerun(state)
    if not top:
        return {"recommendations": [], "rag_chunks": {}, "rag_status": "no_candidates", "rag_branches": [], **rerun}
    recs = [_with_rule(c) for c in top]
    if not settings.llm_enabled():
        return {"recommendations": recs, "rag_chunks": {}, "rag_status": "rule_only", "rag_branches": [], **rerun}
    query = (state.get("search") or {}).get("query")  # 공고 검색에 쓴 검색 문장 → 과업 내용 청크를 dense로
    if pending and state.get("rag_chunks") and all(c["bidNtceNo"] in state["rag_chunks"] for c in top):
        chunks, chunk_search = state["rag_chunks"], state.get("rag_chunk_search")  # 재순위: 같은 후보 → 근거 청크 재사용
        activity.note("RAG", f"근거 청크 {sum(map(len, chunks.values()))}개 재사용 (같은 후보 → 재검색·재임베딩 없음)")
    else:
        search_profile = expand_company(company, state.get("prefs"))  # 청크 검색에는 인터뷰 확장어도 쓴다
        chunks, paths = {}, {}
        with activity.step("RAG", f"공고서 근거 검색 · 공고 {len(top)}건") as done:
            for c in top:
                no = c["bidNtceNo"]
                chunks[no], paths[no] = retrieve_for_company(tender_chunks(by_no_t[no]), search_profile, query=query,
                                                             tender_no=no)
            used = list(paths.values())
            hybrid, bm25 = used.count("hybrid"), used.count("bm25")
            done |= {"message": f"근거 청크 {sum(map(len, chunks.values()))}개 검색 · 벡터+BM25 {hybrid}건, BM25만 {bm25}건"
                                + _chunk_example(top, chunks, by_no_t), "level": "warn" if bm25 else "info"}
        chunk_search = {"paths": paths, "query": query}
    judged = with_note(company, state.get("prefs"))  # 핵심 사업·인터뷰 답도 순위 판단·근거 대조에
    # ToT: 첫 순위는 관점별 순위안 여러 개를 동시에 만든다. 비평 재순위(pending)는 고른 안을 고치는 단계라 1개만.
    views = llm.TOT_PERSPECTIVES[:1 if pending else settings.TOT_BRANCHES]
    critique = pending["prompt"] if pending else None
    labels = ([f"비평 반영 {pending['attempt']}회차"] if pending
              else [f"ToT {i}/{len(views)}: {v[0]}" for i, v in enumerate(views, 1)] if len(views) > 1 else [None])
    rank = lambda view, label: llm.rag_rank(judged, top, chunks, by_no_t, critique=critique,  # noqa: E731
                                            perspective=view[1], label=label)
    if len(views) == 1:
        results = [rank(views[0], labels[0])]
    else:
        # 컨텍스트는 이 스레드에서 복사해 넘긴다 (작업 스레드 안에서 복사하면 빈 컨텍스트라 업체 로그·트레이스가 끊긴다)
        ctxs = [contextvars.copy_context() for _ in views]
        activity.note(activity.at(4, "AI 순위"), f"Tree-of-Thought: 관점 {len(views)}개로 순위안 병렬 생성 시작 "
                      f"({' / '.join(v[0] for v in views)})", kind="SIMULATE")
        with ThreadPoolExecutor(len(views)) as pool:
            results = list(pool.map(lambda a: a[0].run(rank, a[1], a[2]), zip(ctxs, views, labels)))
    branches = [{"perspective": v[0], "recommendations": _build(ranked, recs, by_no_t, judged, chunks, company)}
                for v, ranked in zip(views, results) if ranked is not None]
    _log_guard(branches)
    if pending and branches:
        _log_correction(pending, state["recommendations"], branches[0]["recommendations"])
    if not branches:  # 출력 검증 실패 → 룰 순위로 대체
        return {"recommendations": recs, "rag_chunks": chunks, "rag_status": "rule_fallback",
                "rag_chunk_search": chunk_search, "rag_branches": [], **rerun}
    return {"recommendations": branches[0]["recommendations"], "rag_chunks": chunks, "rag_status": "llm",
            "rag_chunk_search": chunk_search, "rag_branches": branches if len(branches) > 1 else [], **rerun}


def _chunk_example(top: list[dict], chunks: dict[str, list[dict]], by_no_t: dict[str, dict]) -> str:
    """로그용: 1위 후보에서 찾은 첫 근거 조항 (조항 제목·쪽수·앞부분)."""
    for c in top:
        if hits := chunks.get(c["bidNtceNo"]):
            h = hits[0]
            text = " ".join((h.get("text") or "").split())[:50]
            return (f"\n예: '{by_no_t[c['bidNtceNo']]['bidNtceNm'][:24]}' → 「{h.get('section') or '본문'}」 "
                    f"p.{h.get('page')} \"{text}…\"")
    return ""


def _log_guard(branches: list[dict]) -> None:
    """환각 방지: LLM이 쓴 근거를 공고서 원문·필드와 대조한 결과 (순위안마다)."""
    if not branches:
        return
    rows = []
    for b in branches:
        llm_part = [r["llm"] for r in b["recommendations"]]
        kept, dropped = sum(len(x["reasons"]) for x in llm_part), sum(x["dropped"] for x in llm_part)
        added = sum(x["supplemented"] for x in llm_part)
        rows.append((b["perspective"], kept, dropped, added))
    head = "근거 원문 대조 (인용문이 공고서 청크에 그대로 있는지 · 필드 값이 실제와 같은지)"
    lines = [f"{'[' + p + '] ' if len(rows) > 1 else ''}LLM 근거 {k + d}개 중 {k}개 통과 · {d}개 기각"
             + (f" · 기각으로 부족한 자리 룰 근거 {a}개 보충" if a else "") for p, k, d, a in rows]
    activity.note(activity.at(4, "원문 대조"), head + "\n" + "\n".join(lines), kind="GUARD")


def _log_correction(pending: dict, before: list[dict], after: list[dict]) -> None:
    """비평 프롬프트로 다시 매긴 순위가 직전 순위에서 어떻게 바뀌었는지."""
    prev = {r["bidNtceNo"]: r["rank"] for r in before}
    moves = sorted(((r, prev[r["bidNtceNo"]]) for r in after if prev.get(r["bidNtceNo"]) not in (None, r["rank"])),
                   key=lambda m: -abs(m[0]["rank"] - m[1]))
    flagged = sum(bool(r.get("qualification_flags")) for r in after)
    lines = [f"'{r['bidNtceNm'][:24]}' {old}위 → {r['rank']}위" for r, old in moves[:3]]
    activity.note(activity.at(4, "AI 순위"), f"Self-correction {pending['attempt']}회차 재순위 완료: 순위 변동 {len(moves)}건 · "
                             f"자격 의심 표시 {flagged}건" + "".join(f"\n{x}" for x in lines), kind="REFLECT")


def _build(ranked: list[dict], recs: list[dict], by_no_t: dict[str, dict], judged: dict,
           chunks: dict[str, list[dict]], company: dict) -> list[dict]:
    """LLM 순위 → 추천 목록. 근거는 원문 대조를 통과한 것만, 2개 미만이면 룰 근거로 보충."""
    by_no = {c["bidNtceNo"]: c for c in recs}
    out = []
    for i, r in enumerate(ranked, 1):
        base, t = by_no[r["bidNtceNo"]], by_no_t[r["bidNtceNo"]]
        llm_reasons = check_evidence_sources(r["reasons"], t, judged, chunks[r["bidNtceNo"]])
        shown = list(llm_reasons)
        if len(shown) < 2:  # 출처 확인된 근거가 2개 미만이면 룰 근거 보충
            shown += rule_reasons(t, company, soft_score(t, company))[: 3 - len(shown)]
        out.append({**base, "rank": i, "reasons": shown, "source": "rag", "journey": {**base.get("journey", {}), "rag": i},
                    "qualification_flags": r.get("qualification_flags", []),
                    "pdf_evidence": bool(chunks[r["bidNtceNo"]]),
                    "llm": {"rank": i, "reasons": llm_reasons, "dropped": len(r["reasons"]) - len(llm_reasons),
                            "supplemented": len(shown) - len(llm_reasons),
                            "qualification_flags": r.get("qualification_flags", []),
                            "pdf_evidence": bool(chunks[r["bidNtceNo"]])}})
    return out
