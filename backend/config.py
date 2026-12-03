"""환경변수(.env) 읽기. 경로·모델명은 여기서만 읽는다."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(key: str, default: str) -> Path:
    p = Path(os.getenv(key) or default)
    return p if p.is_absolute() else ROOT / p


TENDERS_FILE = _path("TENDERS_FILE", "data/raw/tenders_202605.json")
COMPANIES_DIR = _path("COMPANIES_DIR", "data/companies")
# 업체 문서(회사소개서 등 txt/md/pdf): <COMPANY_DOCS_DIR>/<업체ID>/ — 제안서 초안을 LLM이 채울 때 근거로 검색
COMPANY_DOCS_DIR = _path("COMPANY_DOCS_DIR", "data/companies/docs")
REGION_LIMITS_FILE = _path("REGION_LIMITS_FILE", "data/region_limits.csv")
PDF_DIR = _path("PDF_DIR", "data/pdfs")
CHROMA_DIR = _path("CHROMA_DIR", "data/chroma")
SQLITE_PATH = _path("SQLITE_PATH", "data/app.db")

# keyword(임베딩 없음) | bge(로컬 BGE-M3) | azure(Azure OpenAI 임베딩 API, EMBEDDING_MODEL = 배포 이름)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "keyword")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
# azure 벡터 차원: pgvector 스키마 vector(1024)·HNSW 2000차원 제한 → text-embedding-3의 dimensions로 줄여 받는다
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
# S2 의미 유사도: 업체 키워드↔전체 공고 코사인 분포의 SEM_LO_PCT 백분위 이하 0점, SEM_HI_PCT 이상 1점
# (BGE-M3 실측: 코사인 절대값이 업체마다 0.40~0.66으로 달라 고정 임계값 대신 업체별 백분위 사용)
SEM_LO_PCT = float(os.getenv("SEM_LO_PCT", "50"))
SEM_HI_PCT = float(os.getenv("SEM_HI_PCT", "97"))
# RAG 청크 검색에 BGE-M3 dense도 쓴다 (BM25와 RRF). 벡터는 상위 공고의 청크만 계산해 pgvector에 저장
CHUNK_EMBEDDING = os.getenv("CHUNK_EMBEDDING", "1") == "1"
# 청크 벡터 DB (docker compose up -d). 연결 실패 시 청크 검색은 BM25만
PGVECTOR_DSN = os.getenv("PGVECTOR_DSN", "postgresql://postgres:postgres@localhost:5432/ai_master")
# 공고 검색(1단계)에 PDF 본문 순위도 RRF로 넣는다 (공고마다 질의↔청크 코사인 상위 BODY_TOP개 평균).
# 청크 벡터를 미리 계산해야 함: scripts/warm_chunk_vectors.py --all. DB를 못 쓰면 본문 순위 없이 진행
BODY_SEARCH = os.getenv("BODY_SEARCH", "0") == "1"
BODY_TOP = int(os.getenv("BODY_TOP", "3"))
QUERY_CACHE = _path("QUERY_CACHE", "data/query_cache.json")  # 업체 프로필별 LLM 검색 문장 (실행마다 바뀌지 않게 고정)
VERIFY_GOLD = _path("VERIFY_GOLD", "data/eval/verify_gold.json")  # 검증 정답셋 (평가 스크립트 전용, 런타임 판정에는 쓰지 않음)
SCORE_WEIGHTS = tuple(float(w) for w in os.getenv("SCORE_WEIGHTS", "0.35,0.30,0.20,0.15").split(","))
TOP_K = int(os.getenv("TOP_K", "10"))
# 검증 서브에이전트가 재평가할 상위 건수 (1~10). 확인된 부적격은 맨 뒤로 빠지므로, 빈자리를 채우는 공고도 검증되게 상위 10건 전체
VERIFY_TOP_N = int(os.getenv("VERIFY_TOP_N", "10"))
# 검증(5단계) 결과와 4단계 순위가 어긋나면(자체 점검 불통과) 비평 프롬프트로 공고서 근거 순위(4단계)를 다시 돌리는 최대 횟수 (0~2)
VERIFY_MAX_RETRY = max(0, min(int(os.getenv("VERIFY_MAX_RETRY", "2")), 2))
# ToT: 4단계 순위안을 관점별로 몇 개 만들지 (1이면 끔, 최대 3). 5단계 검증 결과로 가장 나은 안을 고른다
TOT_BRANCHES = max(1, min(int(os.getenv("TOT_BRANCHES", "3")), 3))
FETCH_PDFS = os.getenv("FETCH_PDFS", "1") == "1"

# 나라장터 입찰공고 API 수집 (조회 범위는 API 제한상 최대 7일씩 나눠 요청)
DATA_GO_KR_KEY = os.getenv("DATA_GO_KR_KEY")
TENDER_API_BASE = "http://apis.data.go.kr/1230000/ad/BidPublicInfoService02"
TENDER_COLLECT_FROM = os.getenv("TENDER_COLLECT_FROM", "202606010000")  # YYYYMMDDHHMM, 26년 6월 공고부터
API_MAX_RANGE_DAYS = 7
USR_INFO_API_BASE = "http://apis.data.go.kr/1230000/ao/UsrInfoService02"  # 나라장터 사용자정보(조달업체) 서비스
TENDERS_API_DIR = _path("TENDERS_API_DIR", "data/raw/api")  # scripts/collect_tenders.py 저장 위치 (7일 구간별 파일)
# 앱이 추천에 쓰는 공고: 수집 폴더(마감 전 공고만)가 있으면 그것, 없으면 기존 500건 파일.
# 평가 스크립트는 정답셋이 500건 기준이라 계속 TENDERS_FILE을 쓴다
TENDERS_SOURCE = _path("TENDERS_SOURCE", str(TENDERS_API_DIR if any(TENDERS_API_DIR.glob("*.json")) else TENDERS_FILE))

LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "180"))
# 채팅 LLM은 Claude (Anthropic API). 임베딩은 Claude에 없어서 EMBEDDING_PROVIDER(bge·azure·keyword)로 따로 고른다
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")  # low | medium | high | xhigh | max
LLM_KEYS = ("ANTHROPIC_API_KEY",)
AZURE_KEYS = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "OPENAI_API_VERSION")  # azure 임베딩 전용


def embedding_enabled() -> bool:
    return EMBEDDING_PROVIDER in ("bge", "azure")


def llm_enabled() -> bool:
    return all(os.getenv(k) for k in LLM_KEYS)


def chat_model_name() -> str:
    """화면 표시용 채팅 모델 이름."""
    return CLAUDE_MODEL


class _Reply:
    def __init__(self, content: str):
        self.content = content


class ClaudeLLM:
    """Claude 채팅 모델. 호출부가 쓰던 LangChain 모양(with_structured_output·with_config·invoke)만 맞춘 얇은 어댑터."""

    def __init__(self, schema=None):
        import anthropic

        self._client = anthropic.Anthropic(timeout=LLM_TIMEOUT, max_retries=2)
        self._schema = schema

    def with_structured_output(self, schema):
        llm = ClaudeLLM.__new__(ClaudeLLM)
        llm._client, llm._schema = self._client, schema
        return llm

    def with_config(self, **_):
        return self

    def invoke(self, prompt: str):
        args = dict(model=CLAUDE_MODEL, max_tokens=16000, messages=[{"role": "user", "content": prompt}],
                    output_config={"effort": CLAUDE_EFFORT},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default")  # 안전 거절 시 서버가 다른 모델로 재시도
        if self._schema is None:
            res = self._client.beta.messages.create(**args)
        else:
            res = self._client.beta.messages.parse(**args, output_format=self._schema)
        if res.stop_reason == "refusal":
            raise RuntimeError(f"Claude 응답 거절 ({getattr(res.stop_details, 'category', None)})")
        if self._schema is None:
            return _Reply("".join(b.text for b in res.content if b.type == "text"))
        if res.parsed_output is None:
            raise ValueError(f"구조화 출력 없음 (stop_reason={res.stop_reason})")
        return res.parsed_output


@lru_cache
def get_llm():
    """Claude 채팅 모델. 키가 없으면 None (호출부가 룰로 폴백)."""
    if not llm_enabled():
        return None
    return ClaudeLLM()
