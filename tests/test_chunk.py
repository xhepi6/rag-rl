from pipeline.chunk import body_size, build_chunks

W = 800  # page width


def b(x, y, text, size=9.0, w=120, h=None):
    h = h if h is not None else 10 + len(text) // 20
    return {"bbox": [x, y, x + w, y + h], "text": text, "size": size}


BODY_A = "Kuvendi i Krahinës mbajti mbledhjen e rregullt ku u diskutua për planin e zhvillimit. " * 3
BODY_B = "Minatorët e Trepçës tejkaluan planin mujor të prodhimit të plumbit dhe zinkut sivjet. " * 3


def test_body_size_is_char_weighted_median():
    blocks = [b(0, 0, "x" * 1000, 9), b(0, 50, "HEAD", 20), b(0, 90, "y" * 500, 8)]
    assert body_size(blocks) == 9


def test_headlines_start_chunks_and_prefix_their_body():
    blocks = [
        b(50, 40, "KUVENDI MBLODHI", size=18), b(50, 70, BODY_A),
        b(400, 40, "REKORD NË TREPÇË", size=18), b(400, 70, BODY_B),
    ]
    chunks = build_chunks(blocks, "1981-04-01", 2, W)
    assert [c["headline"] for c in chunks] == ["KUVENDI MBLODHI", "REKORD NË TREPÇË"]
    assert chunks[0]["text_clean"].startswith("KUVENDI MBLODHI\nKuvendi i Krahinës")
    assert "Trepçës" not in chunks[0]["text_clean"]
    assert chunks[1]["chunk_id"] == "1981-04-01-p2-c001"
    assert chunks[0]["page"] == 2 and chunks[0]["issue_date"] == "1981-04-01"


def test_short_fragments_are_kept_inside_neighbours():
    blocks = [b(50, 40, BODY_A), b(50, 120, "në Prishtinë,", w=40), b(50, 140, BODY_A)]
    chunks = build_chunks(blocks, "1981-04-01", 1, W)
    assert len(chunks) == 1
    assert "në Prishtinë," in chunks[0]["text_clean"]


def test_column_flow_continues_the_same_article():
    blocks = [b(50, 40, "TITULLI", size=18), b(50, 70, BODY_A[:120]), b(250, 40, BODY_A[:120])]
    chunks = build_chunks(blocks, "1981-04-01", 1, W)
    assert len(chunks) == 1 and chunks[0]["headline"] == "TITULLI"


def test_size_target_splits_and_keeps_headline_on_continuations():
    blocks = [b(50, 0, "TITULLI", size=18)] + [b(50, 20 + i * 40, BODY_A) for i in range(8)]
    chunks = build_chunks(blocks, "1981-04-01", 1, W, target=600, max_chars=1000)
    assert len(chunks) > 1
    assert all(c["headline"] == "TITULLI" for c in chunks)
    assert all(len(c["text_clean"]) <= 1000 + len("TITULLI") + 1 for c in chunks)


def test_oversized_block_is_split_not_dropped():
    big = "fjalë " * 1000  # 6000 chars, one block
    chunks = build_chunks([b(50, 0, big)], "1981-04-01", 1, W, target=1200, max_chars=2000)
    assert len(chunks) >= 3
    assert sum(c["text_clean"].count("fjalë") for c in chunks) == 1000
    assert all(len(c["text_clean"]) <= 2000 for c in chunks)


def test_uniform_font_size_still_chunks():
    blocks = [b(50, i * 40, BODY_A) for i in range(10)]
    chunks = build_chunks(blocks, "1981-04-01", 1, W, target=1200)
    assert chunks and all(c["headline"] is None for c in chunks)
    assert sum(len(c["text_clean"]) for c in chunks) >= 10 * len(BODY_A.strip()) * 0.95


def test_noise_only_page_gives_nothing_and_newlines_collapse():
    assert build_chunks([b(10, 10, "DB"), b(10, 30, "6")], "1981-04-01", 1, W) == []
    chunks = build_chunks([b(50, 0, "të \nri \nideopolitik \nofensiv dhe me- \ntoda të reja " * 5)],
                          "1981-04-01", 1, W)
    assert "\n" not in chunks[0]["text_clean"]
    assert "metoda" in chunks[0]["text_clean"]


def test_bbox_is_union_and_ids_are_stable():
    blocks = [b(50, 40, BODY_A), b(60, 200, BODY_A)]
    one = build_chunks(blocks, "1981-04-01", 3, W)
    two = build_chunks(blocks, "1981-04-01", 3, W)
    assert one == two
    x0, y0, x1, y1 = one[0]["bbox"]
    assert (x0, y0) == (50, 40) and x1 == 180 and y1 > 200


def test_short_fragments_do_not_merge_columns():
    # Fragments at odd x positions would chain the 8%-of-width clusters into one column.
    left = [b(50, 40 + i * 60, f"LEFT{i} " + BODY_A[:150]) for i in range(4)]
    right = [b(320, 40 + i * 60, f"RIGHT{i} " + BODY_B[:150]) for i in range(4)]
    frags = [b(x, 300 + x, "fragm", w=20) for x in (100, 150, 200, 250, 290)]
    chunks = build_chunks(left + right + frags, "1981-04-01", 1, W, target=5000, max_chars=6000)
    text = " ".join(c["text_clean"] for c in chunks)
    assert text.index("LEFT3") < text.index("RIGHT0")
