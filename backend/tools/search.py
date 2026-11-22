"""추천 검색 (ES 미사용): 업체 → 검색 문장 → 임베딩(dense, pgvector) + BM25(kiwipiepy) → RRF(k=60) → 상위 15건 리랭크.

공고 문서 벡터는 pgvector(tender_docs)에 저장하고 질의와의 유사도도 DB 안에서 계산한다 (메모리·파일 벡터 캐시 없음).
실행경로: semantic(dense+BM25) / keyword_fallback(BM25만 — 임베딩 미설치·실패·EMBEDDING_PROVIDER=keyword·DB 미기동).
리랭커(bge-reranker-v2-m3)는 semantic 경로에서만 시도하고, 실패하면 생략한다.
BODY_SEARCH=1이면 semantic 경로에서 PDF 본문 순위(pgvector 청크)도 RRF에 넣는다.
"""
import hashlib
import logging
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Protocol

from backend import config
from backend.tools import activity
from backend.tracing import traced
from backend.tools.rules import tokenize

log = logging.getLogger(__name__)
RRF_K = 60
RERANK_TOP = 15
_NOUN_TAGS = ("NN", "SL", "SH", "SN", "XR")
MASTER_GENERIC = {"사업", "용역", "서비스", "운영", "지원", "관리", "기획", "대행", "지역", "행사"}  # 공고마다 흔해 사업을 가르지 못하는 말
DOC_FIELDS = ("bidNtceNm", "purchsObjPrdctList", "pubPrcrmntLrgClsfcNm", "pubPrcrmntMidClsfcNm", "pubPrcrmntClsfcNm",
              "dminsttNm")


def tender_doc(tender: dict) -> str:
    return " ".join(str(tender.get(k) or "") for k in DOC_FIELDS)


def master_match(key: str, doc: str) -> bool:
    """핵심 사업이 공고 문서에 있는가: 붙여 쓴 문자열 일치, 또는 일반어를 뺀 키의 명사가 모두 있음
    ('AI 교육' ↔ 'AI 활용 교육', '지역 축제 운영' ↔ '한마음축제 기획')."""
    if key.replace(" ", "").lower() in doc.replace(" ", "").lower():
        return True
    tokens = set(ko_tokens(key)) - MASTER_GENERIC
    return bool(tokens) and tokens <= set(ko_tokens(doc))


def master_first(result: dict, docs: dict[str, str], key: str) -> dict:
    """핵심 사업 일치 공고를 앞으로 (제외는 없다). 일치끼리·나머지끼리는 기존 순서를 지켜 역량·의미 순위를 유지한다."""
    hits = [i for i in result["order"] if master_match(key, docs[i])]
    rest = [i for i in result["order"] if i not in set(hits)]
    return {**result, "order": [*hits, *rest], "master": {"key": key, "hits": len(hits)}}


def template_query(company: dict) -> str:
    biz = ", ".join(company.get("업종", {}).get("대분류", []))
    kws = ", ".join(company.get("역량키워드", []))
    past = ", ".join(h["프로젝트명"] for h in company.get("과거실적", [])[:3])
    return f"{biz} 분야에서 {kws} 역량을 가진 업체가 수행할 용역 공고. 과거 수행 사업: {past}"


# ---------- Retriever 인터페이스 ----------
class Retriever(Protocol):
    def search(self, query: str) -> list[tuple[str, float]]:
        """(문서ID, 점수) 내림차순."""


@lru_cache
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def ko_tokens(text: str) -> list[str]:
    """kiwipiepy 명사·외국어·숫자. 미설치·실패 시 공백/기호 분리로 폴백."""
    try:
        return [t.form for t in _kiwi().tokenize(text) if t.tag.startswith(_NOUN_TAGS)]
    except Exception as e:  # ImportError 포함
        log.warning("kiwipiepy 사용 불가, 단순 분리로 대체: %s", e)
        return list(tokenize(text))


class BM25Retriever:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {i: Counter(ko_tokens(text)) for i, text in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = (sum(self.len.values()) / len(self.len)) if self.len else 0
        df = Counter(w for c in self.tf.values() for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str) -> list[tuple[str, float]]:
        q = set(ko_tokens(query))
        out = []
        for i, tf in self.tf.items():
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) /
                    (tf[w] + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1))) for w in q if w in tf)
            if s > 0:
                out.append((i, round(s, 4)))
        return sorted(out, key=lambda x: (-x[1], x[0]))


def _key(text: str) -> str:
    return hashlib.sha1(f"{config.EMBEDDING_MODEL}\0{text}".encode("utf-8")).hexdigest()


def embed(texts: list[str]):
    """정규화 벡터 (행렬). 매번 새로 계산한다 (벡터 캐시 없음).
    EMBEDDING_PROVIDER=bge(sentence-transformers 설치) 또는 azure(LLM 키) 필요 (아니면 예외)."""
    if not config.embedding_enabled():
        raise RuntimeError(f"EMBEDDING_PROVIDER={config.EMBEDDING_PROVIDER}")
    from backend.tools.retrieval import encode

    return encode(list(texts))


def store_docs(texts: list[str]) -> list[str]:
    """공고 문서 문장을 pgvector(tender_docs)에 넣는다 (없는 것만 임베딩) → 문장별 해시.
    임베딩·DB를 못 쓰면 예외 → 호출부가 BM25·문자열 일치로 대체."""
    if not config.embedding_enabled():
        raise RuntimeError(f"EMBEDDING_PROVIDER={config.EMBEDDING_PROVIDER}")
    from backend.db import vector_store

    keys = [_key(t) for t in texts]
    missing = vector_store.missing_docs(keys)
    if missing:
        todo = list(dict.fromkeys((k, t) for k, t in zip(keys, texts) if k in missing))
        vecs = embed([t for _, t in todo])
        vector_store.save_docs([(k, t, v) for (k, t), v in zip(todo, vecs)])
    return keys


def doc_scores(query_vec, keys: list[str]) -> list[float]:
    """질의 벡터 ↔ 공고 문서(해시 목록) 코사인, keys 순서대로. 계산은 pgvector 안에서."""
    from backend.db import vector_store

    s = vector_store.doc_scores(query_vec, keys)
    return [s.get(k, 0.0) for k in keys]


class DenseRetriever:
    """공고 문서 ↔ 검색 문장 코사인 유사도 (pgvector). 임베딩·DB 실패하면 예외 → 호출부가 keyword_fallback."""

    def __init__(self, docs: dict[str, str]):
        self.ids = list(docs)
        self.keys = store_docs([docs[i] for i in self.ids])

    def search(self, query: str) -> list[tuple[str, float]]:
        scores = doc_scores(embed([query])[0], self.keys)
        return sorted(((i, round(s, 4)) for i, s in zip(self.ids, scores)), key=lambda x: (-x[1], x[0]))


def keyword_similarity(keywords: list[str], docs: dict[str, str], corpus: list[str] | None = None,
                       texts: dict[str, str] | None = None) -> tuple[dict[str, dict] | None, str | None]:
    """키워드 ↔ 공고 의미 유사도. 문서마다 상위 3개 키워드 코사인 평균(단일 최대값보다 노이즈가 적음 — 실측 AUC 0.84→0.86).
    texts(키워드 → 의미 프로필 문장)가 있으면 키워드 대신 그 문장을 임베딩한다.
    0-1 점수는 corpus(전체 공고) 분포의 SEM_LO_PCT~SEM_HI_PCT 백분위로 선형 변환 (업체마다 코사인 수준이 달라서).
    임베딩을 못 쓰면 (None, 사유) → S2는 문자열 일치만."""
    import numpy as np

    keywords = [k for k in dict.fromkeys(keywords) if k]
    if not keywords or not docs:
        return None, "키워드·후보 없음"
    try:
        kv = embed([(texts or {}).get(k, k) for k in keywords])
        doc_keys = store_docs(list(docs.values()))
        ref_keys = store_docs(corpus) if corpus else None
        # 키워드마다 pgvector에서 공고 문서 코사인을 받아 (문서 × 키워드) 행렬로
        sims = np.array([doc_scores(v, doc_keys) for v in kv]).T
        ref = np.array([doc_scores(v, ref_keys) for v in kv]).T if ref_keys else sims
    except Exception as e:
        return None, f"임베딩 미사용: {e}"
    top = min(3, len(keywords))
    agg = lambda m: np.sort(m, axis=1)[:, -top:].mean(axis=1)  # noqa: E731
    ref_agg = agg(ref)
    lo, hi = np.percentile(ref_agg, config.SEM_LO_PCT), np.percentile(ref_agg, config.SEM_HI_PCT)
    out = {}
    for i, row, cos in zip(docs, sims, agg(sims)):
        score = min(1.0, max(0.0, (cos - lo) / (hi - lo))) if hi > lo else 0.0
        out[i] = {"keyword": keywords[int(row.argmax())], "cos": round(float(cos), 4), "score": round(float(score), 3)}
    return out, None


@lru_cache
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL)


def rrf(rankings: dict[str, list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion: Σ 1/(k + rank)."""
    fused: dict[str, float] = {}
    for order in rankings.values():
        for r, i in enumerate(order, 1):
            fused[i] = fused.get(i, 0) + 1 / (k + r)
    return fused


def body_search(query: str, ids: list[str]) -> list[tuple[str, float]]:
    """PDF 본문 순위: pgvector에 저장된 공고 청크와 질의의 코사인 (공고마다 상위 BODY_TOP개 평균). 청크 없는 공고는 빠진다."""
    from backend.db import vector_store

    s = vector_store.tender_scores(embed([query])[0], ids, config.BODY_TOP)
    return sorted(((i, round(v, 4)) for i, v in s.items()), key=lambda x: (-x[1], x[0]))


def rank_table(result: dict) -> dict[str, dict[str, int | None]]:
    """공고마다 단계별 순위 (rule·bm25·dense·body·rrf). 상위 10건 밖에서 놓친 공고도 trace에서 찾을 수 있게."""
    ranks = result.get("ranks", {})
    fused = {i: r for r, i in enumerate(result["order"], 1)}
    return {i: {**{name: ranks[name].get(i) for name in ranks}, "rrf": fused[i]} for i in result["order"]}


@traced("hybrid_search", "retriever", big=("docs", "rule_order"),
        outputs=lambda r: {"path": r["path"], "reason": r["reason"], "lists": r["lists"],
                           "top10": [{"bidNtceNo": i, **r["scores"][i]} for i in r["order"][:10]],
                           "ranks": rank_table(r)})
def hybrid_search(docs: dict[str, str], query: str, rule_order: list[str] | None = None) -> dict:
    """dense + BM25 (+ 룰 점수 순위)를 RRF로 합친다. 반환 order는 문서 전체, scores는 단계별 점수."""
    scores = {i: {"rule_rank": None, "dense": None, "bm25": None, "body": None, "rrf": None, "rerank": None}
              for i in docs}
    rankings = {}
    if rule_order:
        rankings["rule"] = rule_order
        for r, i in enumerate(rule_order, 1):
            scores[i]["rule_rank"] = r
    bm25 = BM25Retriever(docs).search(query)
    rankings["bm25"] = [i for i, _ in bm25]
    for i, s in bm25:
        scores[i]["bm25"] = s
    path, reason = "semantic", None
    try:
        dense = DenseRetriever(docs).search(query)
        rankings["dense"] = [i for i, _ in dense]
        for i, s in dense:
            scores[i]["dense"] = s
    except Exception as e:  # 미설치·모델 로드 실패·설정 off → BM25만
        path, reason = "keyword_fallback", f"임베딩 미사용: {e}"
        log.info(reason)
    if config.BODY_SEARCH and path == "semantic":
        try:
            body = body_search(query, list(docs))
            rankings["body"] = [i for i, _ in body]
            for i, s in body:
                scores[i]["body"] = s
        except Exception as e:  # DB 미기동 등 → 본문 순위 없이
            log.info("본문 순위 생략: %s", e)
    fused = rrf(rankings)
    for i, s in fused.items():
        scores[i]["rrf"] = round(s, 5)
    order = sorted(docs, key=lambda i: (-fused.get(i, 0), i))
    return {"path": path, "reason": reason, "query": query, "order": order, "scores": scores,
            "lists": list(rankings),
            "ranks": {name: {i: r for r, i in enumerate(o, 1)} for name, o in rankings.items()}}


def query_clauses(query: str) -> list[str]:
    """검색 문장을 절(쉼표·줄바꿈) 단위로. 여러 분야를 나열한 문장을 통째로 넣으면 cross-encoder 점수가 첫 절에 쏠린다
    (실측 C001: '축제…, 박람회…, 심포지엄…, 비즈니스 상담회…' 질의에서 '비즈니스상담회 운영' 공고 0.155 → 해당 절만 0.908).
    '관련 표현:'·'요청:' 꼬리는 앞 절과 따로 두지 않고 전체 문장도 후보로 남긴다."""
    parts = [p.strip() for p in re.split(r"[,\n]", query.split(" 관련 표현:")[0].split(" 요청:")[0]) if len(p.strip()) >= 4]
    return [query] + parts if len(parts) > 1 else [query]


def rerank_moves(before: list[str], result: dict, top: int = RERANK_TOP) -> list[dict]:
    """리랭크 전후 순위 (상위 top건). 리랭크에서 밀린 공고를 trace에서 바로 본다."""
    after = {i: r for r, i in enumerate(result["order"], 1)}
    return [{"bidNtceNo": i, "before": r, "after": after[i], "rerank": result["scores"][i]["rerank"]}
            for r, i in enumerate(before[:top], 1)]


@traced("rerank", big=("docs", "result"), outputs=lambda r: {"rerank": r["rerank"], "reason": r["rerank_reason"],
                                                     "top10": [{"bidNtceNo": i, **r["scores"][i]} for i in r["order"][:10]],
                                                     "moves": r.get("moves", [])})
def rerank(result: dict, docs: dict[str, str], top: int = RERANK_TOP) -> dict:
    """상위 top건만 cross-encoder로 재정렬. semantic이 아니거나 실패하면 생략(순서 유지)."""
    if result["path"] != "semantic":
        return {**result, "rerank": "skipped", "rerank_reason": "keyword_fallback 경로"}
    head = result["order"][:top]
    clauses = query_clauses(result["query"])
    try:
        model = config.RERANK_MODEL.rsplit("/", 1)[-1]
        with activity.step("리랭크", f"cross-encoder {model} · 후보 {len(head)}건 × 질의 {len(clauses)}절") as done:
            raw = _reranker().predict([(q, docs[i]) for i in head for q in clauses]).tolist()
            done["message"] = "재정렬 완료"
    except Exception as e:
        log.warning("리랭크 생략: %s", e)
        return {**result, "rerank": "skipped", "rerank_reason": f"리랭커 실패: {e}"}
    for n, i in enumerate(head):  # 공고마다 절별 점수 중 최댓값
        result["scores"][i]["rerank"] = round(float(max(raw[n * len(clauses):(n + 1) * len(clauses)])), 4)
    # 리랭커 단독 순서는 룰 점수를 무시한다(실측: 룰 57.8점이 3위) → 리랭크 순위와 기존 RRF 순위를 다시 RRF
    by_rr = sorted(head, key=lambda i: -result["scores"][i]["rerank"])
    final = rrf({"rerank": by_rr, "fused": head})
    head = sorted(head, key=lambda i: (-final[i], by_rr.index(i)))
    out = {**result, "order": head + result["order"][top:], "rerank": "applied", "rerank_reason": None}
    return {**out, "moves": rerank_moves(result["order"], out, top)}
