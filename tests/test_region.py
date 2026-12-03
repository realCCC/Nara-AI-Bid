from backend.tools.rules import allowed_regions, hard_filter

COMPANY = {"소재지": "광주", "업종": {"대분류": ["ICT 서비스"]}}
BASE = {"bidNtceNo": "R1", "pdfs": [{}], "pubPrcrmntLrgClsfcNm": "ICT 서비스"}


def test_api_region_names_map_to_sido():
    t = {**BASE, "prtcptPsblRgnNms": ["전남광주통합특별시 광산구", "서울특별시"]}
    assert allowed_regions(t, {}) == ["광주", "서울", "전남"]
    assert "H5" not in hard_filter(t, COMPANY, {})
    assert "H5" in hard_filter(t, {**COMPANY, "소재지": "부산"}, {})


def test_no_region_limit_passes():
    assert allowed_regions({**BASE, "prtcptPsblRgnNms": []}, {}) is None
    assert "H5" not in hard_filter({**BASE, "prtcptPsblRgnNms": []}, COMPANY, {})


def test_legacy_csv_mapping_still_used():
    t = {**BASE, "rgnLmtBidLocplcJdgmBssNm": "본사소재지"}
    assert "H5" not in hard_filter(t, COMPANY, {"R1": ["광주"]})
    assert "H5" in hard_filter(t, COMPANY, {})
