"""나라장터 입찰공고 API 연결 테스트 (2026-06 이후 용역 공고 기준).

용역조회 → 첫 공고번호로 참가가능지역·면허제한 조회까지 1건씩 확인한다.
실행: python scripts/test_api.py   (.env 에 DATA_GO_KR_KEY 필요, 디코딩 키)
"""
import sys

from datetime import datetime, timedelta
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import API_MAX_RANGE_DAYS, DATA_GO_KR_KEY as KEY, TENDER_API_BASE as BASE, TENDER_COLLECT_FROM


def call(op: str, **params) -> dict:
    params = {"serviceKey": KEY, "type": "json", "pageNo": 1, "numOfRows": 3, **params}
    r = httpx.get(f"{BASE}/{op}", params=params, timeout=30)
    if '"response"' not in r.text[:200]:  # 오류 응답은 ResponseError 키로 온다
        sys.exit(f"[{op}] HTTP {r.status_code} 오류 응답:\n{r.text[:500]}")
    res = r.json()["response"]
    head, body = res["header"], res.get("body", {})
    print(f"[{op}] {head['resultCode']} {head['resultMsg']} / totalCount={body.get('totalCount')}")
    return body


if __name__ == "__main__":
    if not KEY:
        sys.exit(".env 에 DATA_GO_KR_KEY 를 넣어 주세요.")

    end = datetime.strptime(TENDER_COLLECT_FROM, "%Y%m%d%H%M") + timedelta(days=API_MAX_RANGE_DAYS, minutes=-1)
    body = call("getBidPblancListInfoServc02", inqryDiv=1,
                inqryBgnDt=TENDER_COLLECT_FROM, inqryEndDt=end.strftime("%Y%m%d%H%M"))
    items = body.get("items") or []
    for it in items:
        print(f"  {it['bidNtceNo']}-{it['bidNtceOrd']} {it['bidNtceDt']} {it['bidNtceNm']}")
    if not items:
        sys.exit("공고 0건")

    no, ord_ = items[0]["bidNtceNo"], items[0]["bidNtceOrd"]
    for op in ("getBidPblancListInfoPrtcptPsblRgn02", "getBidPblancListInfoLicenseLimit02"):
        b = call(op, inqryDiv=2, bidNtceNo=no, bidNtceOrd=ord_)
        for it in b.get("items") or []:
            print("  ", {k: v for k, v in it.items() if k in ("prtcptPsblRgnNm", "lcnsLmtNm", "permsnIndstrytyList")})
