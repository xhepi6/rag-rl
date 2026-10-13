from pipeline.naming import parse_issue_date


def test_valid_name():
    assert parse_issue_date("RV-19810401.pdf") == "1981-04-01"


def test_rejects_other_names():
    assert parse_issue_date("RV-1981.zip") is None
    assert parse_issue_date("RV-19810401 (1).pdf") is None
    assert parse_issue_date("._RV-19810401.pdf") is None
    assert parse_issue_date("RV-19810401.PDF") is None


def test_rejects_impossible_dates():
    assert parse_issue_date("RV-19810231.pdf") is None
    assert parse_issue_date("RV-19811301.pdf") is None
