"""나라장터 용역 공고 수집 (TENDER_COLLECT_FROM ~ 현재, 7일 구간마다 파일 1개).

- 저장: data/raw/api/servc_YYYYMMDD_YYYYMMDD.json  (공고 목록 list, 필드명은 API 원본 그대로)
- 공고마다 참가가능지역(prtcptPsblRgnNms)·면허제한(lcnsLmtNms) 목록을 붙인다.
  두 API도 등록일시 범위로 한 번에 받아 공고번호+차수로 매칭 (공고별 호출 X → 일일 트래픽 절약)
- 이어 받기: 이미 끝난 구간 파일은 건너뛰고, 아직 진행 중인 마지막 구간만 다시 받아 덮어쓴다.

실행: python scripts/collect_tenders.py [--force]   (--force: 있는 파일도 다시 받기)
"""
import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import (API_MAX_RANGE_DAYS, DATA_GO_KR_KEY, TENDER_API_BASE, TENDER_COLLECT_FROM,
                            TENDERS_API_DIR)

ROWS = 999
FMT = "%Y%m%d%H%M"


def fetch_all(op: str, bgn: datetime, end: datetime) -> list[dict]:
    """등록일시 구간의 전체 페이지를 받는다."""
    items, page = [], 1
    while True:
        params = {"serviceKey": DATA_GO_KR_KEY, "type": "json", "inqryDiv": 1, "pageNo": page,
                  "numOfRows": ROWS, "inqryBgnDt": bgn.strftime(FMT), "inqryEndDt": end.strftime(FMT)}
        for attempt in range(3):
            try:
                r = httpx.get(f"{TENDER_API_BASE}/{op}", params=params, timeout=60)
                data = r.json()
                break
            except (httpx.HTTPError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(3)
        if "response" not in data:  # 오류는 {"nkoneps...ResponseError": {"header": ...}} 형태
            raise RuntimeError(f"[{op}] {json.dumps(data, ensure_ascii=False)[:300]}")
        head, body = data["response"]["header"], data["response"].get("body", {})
        if head["resultCode"] != "00":
            raise RuntimeError(f"[{op}] {head['resultCode']} {head['resultMsg']}")
        got = body.get("items") or []
        items += got
        if len(got) < ROWS or len(items) >= int(body.get("totalCount", 0)):
            return items
        page += 1


def group(rows: list[dict], field: str) -> dict[tuple, list[str]]:
    out: dict[tuple, list[str]] = {}
    for r in rows:
        if r.get(field):
            out.setdefault((r["bidNtceNo"], r["bidNtceOrd"]), []).append(r[field].strip())
    return out


def collect_window(bgn: datetime, end: datetime) -> list[dict]:
    tenders = fetch_all("getBidPblancListInfoServc02", bgn, end)
    regions = group(fetch_all("getBidPblancListInfoPrtcptPsblRgn02", bgn, end), "prtcptPsblRgnNm")
    licenses = group(fetch_all("getBidPblancListInfoLicenseLimit02", bgn, end), "lcnsLmtNm")
    for t in tenders:
        key = (t["bidNtceNo"], t["bidNtceOrd"])
        t["prtcptPsblRgnNms"] = regions.get(key, [])
        t["lcnsLmtNms"] = licenses.get(key, [])
    return tenders


def windows(start: datetime, now: datetime):
    while start <= now:
        end = start + timedelta(days=API_MAX_RANGE_DAYS, minutes=-1)
        yield start, end
        start = end + timedelta(minutes=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="이미 받은 구간도 다시 받기")
    args = ap.parse_args()
    if not DATA_GO_KR_KEY:
        sys.exit(".env 에 DATA_GO_KR_KEY 를 넣어 주세요.")

    TENDERS_API_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    total = 0
    for bgn, end in windows(datetime.strptime(TENDER_COLLECT_FROM, FMT), now):
        path = TENDERS_API_DIR / f"servc_{bgn:%Y%m%d}_{end:%Y%m%d}.json"
        done = end < now  # 구간이 이미 끝났으면 다시 받을 필요 없음
        if path.exists() and done and not args.force:
            print(f"skip {path.name}")
            continue
        tenders = collect_window(bgn, min(end, now))
        path.write_text(json.dumps(tenders, ensure_ascii=False, indent=1), encoding="utf-8")
        n_rgn = sum(bool(t["prtcptPsblRgnNms"]) for t in tenders)
        n_lcns = sum(bool(t["lcnsLmtNms"]) for t in tenders)
        print(f"save {path.name}: 공고 {len(tenders)}건 (지역제한 {n_rgn} · 면허제한 {n_lcns})"
              + ("" if done else " [진행 중 구간]"))
        total += len(tenders)
    print(f"완료: 새로 받은 공고 {total}건 → {TENDERS_API_DIR}")


if __name__ == "__main__":
    main()
