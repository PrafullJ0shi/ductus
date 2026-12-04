"""v2 additions: writing on printed rules, vector PDF, PDF metadata, page read-back segmentation."""
import cv2
import numpy as np
import pytest

from ductus import markup
from ductus.check import page_words, source_words
from ductus.layout import Layouter, Look, MM
from ductus.paper import make_paper, ruling
from ductus.render import save_pdf
from ductus.synth import WordImage
from ductus.vectorize import coverage, save_vector_pdf, trace_level


def fake_words(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = np.zeros((64, int(rng.integers(30, 90))), np.float32)
        a[24:40, 2:-2] = 0.9
        a[10:24, 4:8] = 0.9
        a[40:52, 10:14] = 0.9
        out.append(WordImage(f"w{i}", a, 40.0, 16.0))
    return out


DOC = "# Heading words\n" + " ".join(f"word{i}" for i in range(120)) + "\n\nTerm :: " + " ".join(f"def{i}" for i in range(60))


def lay(kind, seed=2, look="natural"):
    blocks = markup.parse(DOC, "notes")
    ws = fake_words(sum(1 for b in blocks for _ in markup.block_words(b)), seed)
    deco = [w.deco for b in blocks for w in markup.block_words(b)]
    lk = Look.preset(look)
    lk.xh_mm = 2.56
    L = Layouter(ws, deco, lk, seed=seed, ruling=ruling(kind) if kind else None)
    return L, L.layout(blocks)


def rule_offsets_mm(pages, kind):
    first, pitch, per = ruling(kind)
    step = per * pitch
    off = []
    for pg in pages:
        for pl in pg.words:
            if pl.of is not None:
                continue
            k = round((pl.base - first) / step)
            off.append((first + k * step - pl.base) / MM)    # positive: baseline above the rule
    return np.array(off)


def test_ruling_matches_paper():
    p = make_paper("ruled")
    first, pitch, per = ruling("ruled")
    assert per == 1 and abs(pitch - 8 * MM) < 1e-6
    y = int(round(first)) - 1
    assert p[y:y + 2, 600].mean() < p[y - 6, 600].mean() - 10      # a printed rule is where ruling() says
    assert ruling("white") is None


def test_words_sit_on_the_rules():
    L, pages = lay("ruled")
    off = rule_offsets_mm(pages, "ruled")
    assert np.median(np.abs(off - 0.3)) < 0.45               # about 0.3 mm above the rule (0.11 x-heights)
    assert np.percentile(np.abs(off), 95) < 1.2
    _, free = lay(None)
    free_off = rule_offsets_mm(free, "ruled")
    assert np.median(np.abs(free_off)) > 3 * np.median(np.abs(off - 0.3))


def test_each_line_gets_its_own_rule():
    L, pages = lay("ruled")
    for pg in pages:
        by_line = {}
        for pl in pg.words:
            if pl.of is None:
                by_line.setdefault(round((pl.base - ruling("ruled")[0]) / (8 * MM)), 0)
        assert len(by_line) >= 3


def test_grid_snaps_to_every_second_grid_line():
    _, pages = lay("grid")
    first, pitch, per = ruling("grid")
    assert per == 2
    off = rule_offsets_mm(pages, "grid")
    assert np.median(np.abs(off - 0.3)) < 0.45


def _page_with_ink(kind="white", seed=0):
    paper = make_paper(kind, seed=seed)
    col = np.array([28, 42, 110], np.float32) / 255
    u = np.zeros(paper.shape[:2], np.uint8)
    cv2.putText(u, "Hello", (300, 600), cv2.FONT_HERSHEY_SIMPLEX, 6, 255, 14, cv2.LINE_AA)
    cv2.putText(u, "ink and paper", (300, 1000), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 12, cv2.LINE_AA)
    cov = u.astype(np.float32) / 255
    page = (paper * (1 - cov[..., None] * (1 - col))).astype(np.uint8)
    return page, paper, cov


def test_coverage_inverts_the_multiply_blend():
    for kind in ("white", "ruled", "grid"):
        page, paper, cov = _page_with_ink(kind)
        got = coverage(page, paper, (28, 42, 110))
        assert np.abs(got - cov).mean() < 0.02


def test_vector_pdf_is_valid_small_and_titled(tmp_path):
    page, paper, cov = _page_with_ink("ruled")
    out = tmp_path / "v.pdf"
    info = save_vector_pdf([page], [paper], "ruled", "#1c2a6e", str(out), title="My notes", author="Test Writer")
    data = out.read_bytes()
    assert data.startswith(b"%PDF") and b"/Title (My notes)" in data and b"/Producer (ductus" in data
    assert info["paths"] >= 10 and info["bytes"] < 400_000
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), page[..., ::-1])
    raster = tmp_path / "r.pdf"
    save_pdf([str(png)], str(raster))
    assert info["bytes"] < raster.stat().st_size


def test_vector_pdf_is_reproducible_on_request(tmp_path):
    page, paper, _ = _page_with_ink()
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    save_vector_pdf([page], [paper], "white", "#1c2a6e", str(a), reproducible=True)
    save_vector_pdf([page], [paper], "white", "#1c2a6e", str(b), reproducible=True)
    assert a.read_bytes() == b.read_bytes()
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), page[..., ::-1])
    save_pdf([str(png)], str(tmp_path / "c.pdf"), reproducible=True)
    save_pdf([str(png)], str(tmp_path / "d.pdf"), reproducible=True)
    assert (tmp_path / "c.pdf").read_bytes() == (tmp_path / "d.pdf").read_bytes()


def test_letters_keep_their_holes():
    cov = np.zeros((200, 200), np.float32)
    cv2.circle(cov, (100, 100), 60, 255, 14, cv2.LINE_AA)
    polys = trace_level(cov, 0.5)
    assert len(polys) == 2                                    # an outer and an inner outline: a ring, not a disc


def test_page_words_finds_lines_and_words():
    page = np.full((900, 1600), 255, np.uint8)
    for y in (200, 500):
        for x in (100, 500, 900):
            cv2.rectangle(page, (x, y), (x + 250, y + 60), 40, -1)
    crops, nlines = page_words(page)
    assert nlines == 2 and len(crops) == 6


def test_source_words_skip_markup():
    assert source_words("Term :: the meaning ->\nplain text", "notes") == ["Term", "the", "meaning", "plain", "text"]


def test_snap_works_with_a_border():
    from ductus import border as B
    blocks = markup.parse(DOC, "notes")
    ws = fake_words(sum(1 for b in blocks for _ in markup.block_words(b)), 2)
    deco = [w.deco for b in blocks for w in markup.block_words(b)]
    lk = Look.preset("natural")
    lk.xh_mm = 2.56
    L = Layouter(ws, deco, lk, seed=2, border=B.parse("box-margin"), ruling=ruling("ruled"))
    pages = L.layout(blocks)
    off = rule_offsets_mm(pages, "ruled")
    assert np.median(np.abs(off - 0.3)) < 0.45
