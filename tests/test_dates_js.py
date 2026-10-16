"""web/dates.js, Albanian dates for the site, run under Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

DATES_JS = Path(__file__).resolve().parent.parent / "web" / "dates.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def call(expr):
    script = f"globalThis.window = globalThis; require({json.dumps(str(DATES_JS))}); process.stdout.write(JSON.stringify({expr}));"
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


@pytest.mark.parametrize("iso,long", [
    ("1981-10-16", "e premte, 16 tetor 1981"),
    ("1948-01-08", "e enjte, 8 janar 1948"),
    ("1988-12-30", "e premte, 30 dhjetor 1988"),
    ("1972-02-29", "e martë, 29 shkurt 1972"),
])
def test_long_dates_have_the_weekday(iso, long):
    assert call(f"albanianDate({json.dumps(iso)})") == long


def test_short_dates_and_days_of_the_year():
    assert call('albanianDate("1981-10-16", false)') == "16 tetor 1981"
    assert call("albanianDay(10, 16)") == "16 tetor"
    assert call("albanianDay(3, 1)") == "1 mars"


def test_the_weekday_does_not_depend_on_the_time_zone():
    script = (f"process.env.TZ='Pacific/Kiritimati'; globalThis.window = globalThis; require({json.dumps(str(DATES_JS))});"
              "process.stdout.write(albanianDate('1981-10-16'));")
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert out == "e premte, 16 tetor 1981"
