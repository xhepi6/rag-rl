import json

import httpx

from pipeline.answer_eval import cited_pages, score_answers
from pipeline.cli import main
from pipeline.store import issue_path, write_issue
from tests.fakes import FakeEmbedder

GOLDEN = [{"id": "q1", "question": "Trepçës", "type": "entity",
           "answers": [{"issue_date": "1981-04-01", "page": 1}]},
          {"id": "q2", "question": "Kuvendi", "type": "event",
           "answers": [{"issue_date": "1981-04-02", "page": 3}]}]


def test_cited_pages_reads_the_usual_formats():
    a = 'Sipas burimit "..." (1981-04-01, p. 1) dhe (1981-04-02, f.3), si dhe (1975-03-08, p.14).'
    assert cited_pages(a) == {("1981-04-01", 1), ("1981-04-02", 3), ("1975-03-08", 14)}
    assert cited_pages("Nuk ka informacion.") == set()


def test_score_answers():
    answers = {"q1": "Po (1981-04-01, p.1)", "q2": "Nuk ka informacion në burimet e dhëna."}
    s = score_answers(GOLDEN, answers)
    assert s["cites_correct_page"] == 0.5
    assert s["no_answer"] == 0.5
    assert s["avg_citations"] == 0.5
    assert s["questions"]["q1"]["correct_citation"] is True


def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    write_issue(issue_path(tmp_path, "1981-04-01"), [
        {"chunk_id": "1981-04-01-p1-c000", "issue_date": "1981-04-01", "page": 1,
         "bbox": [0, 0, 1, 1], "text_clean": "Minatorët e Trepçës"},
        {"chunk_id": "1981-04-01-p1-c001", "issue_date": "1981-04-01", "page": 1,
         "bbox": [0, 1, 1, 2], "text_clean": "Teksti tjetër i faqes"}])
    emb = FakeEmbedder()
    main(["embed", "--out", str(tmp_path)], embedder_factory=lambda kind: emb)
    main(["fts", "--out", str(tmp_path)])
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(GOLDEN[:1]), encoding="utf-8")
    return emb, golden


def test_eval_answers_dry_run_calls_nothing(tmp_path, monkeypatch, capsys):
    emb, golden = _setup(tmp_path, monkeypatch)

    def handler(request):
        raise AssertionError("no LLM call in a dry run")

    code = main(["eval-answers", "--out", str(tmp_path), "--golden", str(golden), "--label", "t"],
                embedder_factory=lambda kind: emb, llm_transport=httpx.MockTransport(handler))
    assert code == 0
    assert "DRY RUN" in capsys.readouterr().out


def test_eval_answers_scores_each_variant(tmp_path, monkeypatch, capsys):
    emb, golden = _setup(tmp_path, monkeypatch)
    prompts = []

    def handler(request):
        prompts.append(json.loads(request.content)["messages"][1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Po (1981-04-01, p. 1)"}}]})

    results = tmp_path / "results"
    code = main(["eval-answers", "--out", str(tmp_path), "--golden", str(golden), "--label", "t",
                 "--variants", "chunks", "page", "--results-dir", str(results), "--yes"],
                embedder_factory=lambda kind: emb, llm_transport=httpx.MockTransport(handler))
    assert code == 0
    assert "PAGE CONTEXT" not in prompts[0] and "PAGE CONTEXT:" in prompts[1]
    saved = json.loads((results / "t.json").read_text(encoding="utf-8"))
    assert saved["variants"]["chunks"]["cites_correct_page"] == 1.0
    assert saved["variants"]["page"]["answers"]["q1"].startswith("Po")


def test_local_crops_render_from_the_zips(tmp_path):
    from app.retrieval import Hit
    from pipeline.answer_eval import local_crops
    from tests.conftest import make_pdf, make_zip, two_column_page

    make_zip(tmp_path / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    images_for = local_crops(tmp_path, max_crops=1)
    hits = [Hit("x", "1981-04-01", 1, "t", 1.0, bbox=None),
            Hit("a", "1981-04-01", 1, "t", 1.0, bbox=[10, 10, 200, 200]),
            Hit("b", "1981-04-01", 1, "t", 1.0, bbox=[10, 10, 100, 100]),
            Hit("c", "1999-01-01", 1, "t", 1.0, bbox=[0, 0, 1, 1])]
    images = images_for(hits)
    assert [(im.rank, im.page) for im in images] == [(2, 1)]
    assert images[0].jpeg[:2] == b"\xff\xd8"
    assert images_for([hits[3]]) == []


def test_local_crops_skip_a_bbox_outside_the_page(tmp_path):
    from app.retrieval import Hit
    from pipeline.answer_eval import local_crops
    from tests.conftest import make_pdf, make_zip, two_column_page

    make_zip(tmp_path / "RV-1981.zip", {"RV-19810401.pdf": make_pdf([two_column_page()])})
    hits = [Hit("a", "1981-04-01", 1, "t", 1.0, bbox=[5000, 5000, 5100, 5100])]
    assert local_crops(tmp_path, max_crops=1)(hits) == []
