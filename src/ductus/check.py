"""Read a finished page back: `ductus check page.png --source notes.txt`.

The word read-back in `ductus write` checks each word as it is generated. Everything after that (layout,
ink, paper rules, a phone-photo look) can still hurt legibility, and nothing checked it. This reads
the finished picture the way a person would: find the text lines, cut each line into words at the
wide gaps, OCR every word (TrOCR), and compare the text with what was asked for. The result is a
character error rate (CER) for the whole page and a non-zero exit status when it is above a limit.

It is a check, not a proof: word cutting can merge or split words, and marks such as arrows and ticks
read as noise. Compare pages made by the same version, not against other tools' numbers. The idea of
verifying the finished artifact by reading it back, and refusing to ship a page that does not pass,
comes from valleysonata/noted (MIT), which does it with a vision model.
"""
from __future__ import annotations

import numpy as np

from .segment import baseline_and_xheight, column_runs, find_text_lines
from .verify import cer, normalise


def ink_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(page with the background divided out, ink mask). Printed rules and shading are lighter than
    the ink, so a threshold on the flattened page keeps the ink and drops the paper."""
    import cv2
    g = gray.astype(np.float32)
    bg = cv2.GaussianBlur(cv2.dilate(g, np.ones((41, 41), np.uint8)), (0, 0), 25)
    flat = np.clip(g / np.maximum(bg, 1.0) * 255.0, 0, 255)
    return flat, flat < 140


def page_words(gray: np.ndarray, gap_xh: float = 0.75):
    """Word crops (white background, dark ink) for a page, in reading order, with their line index."""
    import cv2
    flat, mask = ink_mask(gray)
    alpha = mask.astype(np.float32)
    lines = find_text_lines(alpha)
    xhs = []
    for a, b in lines:
        xhs.append(baseline_and_xheight(alpha[a:b])[1])
    xh = float(np.median(xhs)) if xhs else 30.0
    clean = np.where(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, flat, 255).astype(np.uint8)
    out = []
    for li, (a, b) in enumerate(lines):
        cols = mask[a:b].any(axis=0)
        runs = column_runs(cols)
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] < gap_xh * xh:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(r)
        for x0, x1 in merged:
            if x1 - x0 < 0.5 * xh:
                continue
            out.append((li, clean[max(0, a - 4):b + 4, max(0, x0 - 4):x1 + 4]))
    return out, len(lines)


def source_words(text: str, mode: str = "plain") -> list[str]:
    from . import markup
    return [w.text for b in markup.parse(text, mode) for w in markup.block_words(b)]


def check_page(gray: np.ndarray, source: str, mode: str = "plain", reader=None, small: bool = False) -> dict:
    """OCR the page and compare with `source` (markup text). Returns the read text and the scores."""
    crops, nlines = page_words(gray)
    if reader is None:
        from .verify import Reader, OCR_MODEL, OCR_SMALL
        reader = Reader(OCR_SMALL if small else OCR_MODEL)
    texts = reader.read([c for _, c in crops]) if crops else []
    want = source_words(source, mode)
    read = " ".join(texts)
    ref = " ".join(want)
    return {
        "lines_found": nlines,
        "words_found": len(crops),
        "words_expected": len(want),
        "cer_raw": round(cer(ref, read), 4),
        "cer_norm": round(cer(normalise(ref), normalise(read)), 4),
        "read": read,
    }
