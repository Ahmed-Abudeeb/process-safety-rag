from psrag.chunking import chunk_fixed, chunk_pages, chunk_structure, is_heading
from psrag.parse import _repeated_lines, clean_page_lines, normalize_text


def test_normalize_ligatures_and_quotes():
    assert normalize_text("ﬁre “valve” – test") == 'fire "valve" - test'


def test_clean_page_lines_dehyphenates_and_drops_boilerplate():
    lines = ["U.S. Chemical Safety Board", "The over-", "pressure event lifted the", "relief valve.", "", "12"]
    text = clean_page_lines(lines, {"u.s. chemical safety board"})
    assert "overpressure event lifted the relief valve." in text
    assert "Chemical Safety Board" not in text
    assert "12" not in text


def test_repeated_lines_detects_headers():
    pages = [["CSB Report", f"Page {i}", f"unique text {chr(97+i)}"] for i in range(10)]
    rep = _repeated_lines(pages)
    assert "csb report" in rep and "page #" in rep
    assert not any(k.startswith("unique") for k in rep)


def test_is_heading():
    assert is_heading("2.1 Pressure Relief Systems")
    assert is_heading("KEY FINDINGS")
    assert is_heading("Management Of Change")
    assert not is_heading("The valve was opened by the operator at 1:20 p.m.")


def test_fixed_chunking_overlap_and_pages(pages):
    ch = chunk_fixed(pages, size_words=50, overlap_words=10)
    assert len(ch) > 3
    w0, w1 = ch[0].text.split(), ch[1].text.split()
    assert w0[-10:] == w1[:10]                      # overlap preserved
    assert ch[0].page_start == 1 and ch[-1].page_end == 2


def test_structure_chunking_keeps_sections(pages):
    ch = chunk_structure(pages, target_words=80, max_words=120, min_words=10)
    sections = {c.section for c in ch}
    assert "2.1 Pressure Relief Systems" in sections
    assert all(len(c.text.split()) <= 130 for c in ch)   # max + section prefix
    assert any(c.text.startswith("[KEY FINDINGS]") for c in ch)
    assert len({c.chunk_id for c in ch}) == len(ch)


def test_chunk_pages_dispatch(pages):
    assert chunk_pages(pages, "fixed", {"size_words": 40, "overlap_words": 5})
    try:
        chunk_pages(pages, "nope", {})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError


def test_toc_page_detection():
    from psrag.parse import is_toc_page

    toc = " ".join(f"{i}.{j} Section title here" for i in range(1, 5) for j in range(1, 6))
    assert is_toc_page(toc)
    assert is_toc_page("Table of Contents\n1 Background")
    assert not is_toc_page("The operator opened valve 3.2 at 10:40 p.m. and the drum overfilled. " * 10)
