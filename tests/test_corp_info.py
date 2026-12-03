from backend.tools.corp_info import normalize_bizno


def test_normalize_bizno():
    assert normalize_bizno("306-81-34668") == "3068134668"
    assert normalize_bizno("6168122531") == "6168122531"
    assert normalize_bizno("1234567890") is None  # 검증번호 불일치
    assert normalize_bizno("0000000000") is None
    assert normalize_bizno("123") is None


def test_bizno_company_saved_without_password(tmp_path):
    from backend.db import repository as repo
    from backend.tools.corp_info import missing_fields

    db = tmp_path / "t.db"
    repo.init_db(db)
    profile = {"업체ID": "3068134668", "사업자등록번호": "3068134668", "회사명": "테스트", "소재지": "세종",
               "보유면허": ["건축공사업/0002"]}
    repo.save_bizno_company(profile, db)
    loaded = repo.load_company_profile("3068134668", db)
    assert loaded["보유면허"] == ["건축공사업/0002"]
    assert missing_fields(loaded) == ["업종", "역량키워드", "참여가능금액"]
    assert not repo.login("3068134668", "", db)["ok"]  # 비밀번호 로그인 불가

    loaded |= {"업종": {"대분류": ["ICT 서비스"]}, "역량키워드": ["AI"], "참여가능금액": {"최소": 0, "최대": 1}, "중소기업여부": True}
    repo.save_bizno_company(loaded, db)
    again = repo.load_company_profile("3068134668", db)
    assert missing_fields(again) == [] and again["중소기업여부"] is True
