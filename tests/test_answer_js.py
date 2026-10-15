"""web/answer.js, the answer formatter all three /v/ designs share, run under Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ANSWER_JS = Path(__file__).resolve().parent.parent / "web" / "answer.js"
SOURCES = [{"date": "1960-01-25", "page": 10}, {"date": "1974-11-19", "page": "3"}]

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def fmt(text, sources=SOURCES):
    """formatAnswer with a cite callback that marks links as [[index|text]]."""
    script = (
        "globalThis.window = globalThis;"
        f"require({json.dumps(str(ANSWER_JS))});"
        f"process.stdout.write(formatAnswer({json.dumps(text)}, {json.dumps(sources)},"
        " (i, date, page, t) => `[[${i}|${date}|${page}|${t}]]`));"
    )
    return subprocess.run(["node", "-e", script], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def test_plain_text_is_one_paragraph():
    assert fmt("Universiteti u hap.") == "<p>Universiteti u hap.</p>"


def test_html_in_the_answer_is_escaped():
    assert fmt('<img src=x onerror="alert(1)"> & ok') == \
        "<p>&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; ok</p>"


@pytest.mark.parametrize("cite", ["1960-01-25, p. 10", "1960-01-25, p.10", "1960-01-25, f.10",
                                  "1960-01-25, f. 10", "1960-01-25, faqja 10", "1960-01-25,p.10"])
def test_every_citation_form_links_its_source(cite):
    assert fmt(f"U hap ({cite}).") == f"<p>U hap ([[0|1960-01-25|10|{cite}]]).</p>"


def test_several_citations_in_one_bracket_each_link():
    out = fmt("Dy burime (1960-01-25, p. 10; 1974-11-19, f. 3).")
    assert out == ("<p>Dy burime ([[0|1960-01-25|10|1960-01-25, p. 10]]; "
                   "[[1|1974-11-19|3|1974-11-19, f. 3]]).</p>")


def test_a_citation_to_no_returned_source_stays_text():
    assert fmt("Tjetër (1999-01-01, p. 2).") == "<p>Tjetër (1999-01-01, p. 2).</p>"


def test_bold_and_italic_render_instead_of_asterisks():
    assert fmt("**Universiteti** u hap *atëherë*.") == \
        "<p><strong>Universiteti</strong> u hap <em>atëherë</em>.</p>"


def test_bullet_lines_become_a_list():
    out = fmt("Ngjarjet:\n* E para (1960-01-25, p. 10)\n- E dyta\n\nPërfundim.")
    assert out == ("<p>Ngjarjet:</p><ul><li>E para ([[0|1960-01-25|10|1960-01-25, p. 10]])</li>"
                   "<li>E dyta</li></ul><p>Përfundim.</p>")


def test_numbered_lines_become_an_ordered_list():
    assert fmt("1. Një\n2) Dy") == "<ol><li>Një</li><li>Dy</li></ol>"


def test_blank_lines_split_paragraphs_and_headings_lose_their_hashes():
    assert fmt("## Përmbledhje\nRreshti një\nrreshti dy\n\nTjetër") == \
        "<p><strong>Përmbledhje</strong></p><p>Rreshti një<br>rreshti dy</p><p>Tjetër</p>"


def test_stray_asterisks_are_dropped():
    assert fmt("Fjalë ** e mbetur") == "<p>Fjalë  e mbetur</p>"


def test_empty_answer_gives_nothing():
    assert fmt("") == ""
