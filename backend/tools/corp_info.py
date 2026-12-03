"""사업자등록번호 → 나라장터 조달업체 정보 (사용자정보서비스) → 업체 프로필 일부.

API로 채우는 항목: 회사명, 소재지(시·도), 보유면허(유효 업종 '업종명/코드'), 업무구분, 종업원수.
역량키워드·참여가능금액·선호계약방식·중소기업여부·업종 대분류는 API에 없어 인터뷰에서 받는다 (MISSING_FIELDS).
"""
import re

import httpx

from backend.config import DATA_GO_KR_KEY, USR_INFO_API_BASE
from backend.tools.rules import SIDO

MISSING_FIELDS = ("업종", "역량키워드", "참여가능금액", "선호계약방식", "중소기업여부", "과거실적")
CONTRACT_METHODS = ("일반경쟁", "제한경쟁", "수의계약")


def missing_fields(profile: dict) -> list[str]:
    """추천을 돌리려면 꼭 있어야 하는데 비어 있는 항목 (H3 업종·S2 역량키워드·H6 참여가능금액).
    중소기업여부·선호계약방식은 같은 입력 폼에서 함께 저장한다."""
    out = []
    if not (profile.get("업종") or {}).get("대분류"):
        out.append("업종")
    if not profile.get("역량키워드"):
        out.append("역량키워드")
    if not profile.get("참여가능금액"):
        out.append("참여가능금액")
    return out


def normalize_bizno(s: str) -> str | None:
    """숫자 10자리 + 사업자등록번호 검증번호(마지막 자리)가 맞으면 하이픈 없는 번호, 아니면 None."""
    digits = re.sub(r"\D", "", s or "")
    if len(digits) != 10 or not int(digits):
        return None
    d = [int(c) for c in digits]
    total = sum(x * w for x, w in zip(d[:9], (1, 3, 7, 1, 3, 7, 1, 3, 5))) + d[8] * 5 // 10
    return digits if (10 - total % 10) % 10 == d[9] else None


def _items(op: str, **params) -> list[dict]:
    r = httpx.get(f"{USR_INFO_API_BASE}/{op}", timeout=20,
                  params={"ServiceKey": DATA_GO_KR_KEY, "type": "json", "pageNo": 1, "numOfRows": 100, **params})
    data = r.json()
    if "response" not in data:
        raise RuntimeError(f"[{op}] {str(data)[:200]}")
    head = data["response"]["header"]
    if head["resultCode"] != "00":
        raise RuntimeError(f"[{op}] {head['resultCode']} {head['resultMsg']}")
    return data["response"].get("body", {}).get("items") or []


def _sido(region: str) -> str:
    first = (region or "").split()[0] if region else ""
    return SIDO.get(first, (first,))[0] if first else ""


def fetch_corp_profile(bizno: str) -> dict | None:
    """나라장터 미등록 업체면 None."""
    # 없는 번호에도 다른 업체를 돌려주는 경우가 있어 응답 사업자번호를 다시 대조한다
    basic = [x for x in _items("getPrcrmntCorpBasicInfo02", inqryDiv=3, bizno=bizno) if x.get("bizno") == bizno]
    if not basic:
        return None
    b = next((x for x in basic if x.get("hdoffceDivNm") == "본사"), basic[0])
    industries = _items("getPrcrmntCorpIndstrytyInfo02", inqryDiv=1, bizno=bizno)
    valid = [i for i in industries if "경과" not in (i.get("indstrytyStatsNm") or "")]  # 유효기간 경과 업종 제외
    return {
        "업체ID": bizno,
        "사업자등록번호": bizno,
        "회사명": b.get("corpNm", ""),
        "소재지": _sido(b.get("rgnNm") or b.get("adrs", "")),
        "보유면허": [f"{i['indstrytyNm']}/{i['indstrytyCd']}" for i in valid],
        "업무구분": b.get("corpBsnsDivNm", ""),
        "종업원수": int(b["emplyeNum"]) if str(b.get("emplyeNum", "")).isdigit() else None,
        "출처": "나라장터 사용자정보서비스",
    }
