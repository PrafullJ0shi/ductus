# Changelog

All notable changes are listed here. Versions follow semantic versioning.

## 2.0.0 - 2026-12-04

Not a blind-test release: the detector numbers in [BLIND_TEST.md](docs/BLIND_TEST.md) are unchanged
and were not re-run (logistic 91.3%, small CNN 69.9%, ResNet-18 98.5%). Ideas from reading
[noted](https://github.com/valleysonata/noted) (MIT) and other tools
([RELATED_TOOLS.md](docs/RELATED_TOOLS.md)); no code was copied. The measurements below are from
one page each and are indications, not a benchmark.

- `--snap`: writing sits on the printed rules of ruled paper (opt-in on grid). Median baseline distance
  to the rule on one 84-word page: 1.66 mm to 0.37 mm (ruled), 1.72 mm to 0.49 mm (grid).
  `scripts/snap_metric.py` measures it.
- `--vector-pdf`: ink as closed outlines and paper rules as lines. 0.57 MB against 5.4 MB on one page;
  ink-mask overlap with the picture 0.79. `scripts/vector_compare.py` measures it.
- `ductus check`: reads a finished page back with OCR and compares it with the source text.
- PDF metadata: producer `ductus`, `--title`, `--author`, `--reproducible-pdf`.
- Fix: `Reader.read` crashed with a list of `None` token limits when the batch had more than one crop
  (it had been worked around in `profile.py`).
- Tests: `tests/test_noted_ideas.py` (11 tests).

## 1.0.0 - 2026-11-27

First stable release. Benchmark: normalised CER 0.038 (raw 0.108) on the 4 main test lines.
A new 84-word page took 84 s by default on a CPU, 36 s with `--fast`, and 22 s when the words
were already in the word bank ([round 7](docs/BENCHMARK.md#round-7-more-speed-ideas-measured-one-by-one)).
The blind test is not passed yet (see [BLIND_TEST.md](docs/BLIND_TEST.md)).

- Default writer is the Graves RNN (plain, print-like letters), with diffusion as the fallback
  for words it cannot write or that still fail the read-back (`--engine`).
- Strict read-back by default (`--legibility strict`): every word must pass the line and the
  word check; a letter-shape check rewrites looped `f`, `r` and ascenders (`--allow-loops` to
  keep them).
- Docs: new [PENS.md](docs/PENS.md), rewritten [INK.md](docs/INK.md), [HABITS.md](docs/HABITS.md),
  [FAQ.md](docs/FAQ.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md) with a new diagram, an option
  table in the README and CLI reference that matches `cli.py`, and `scripts/check_links.py`.
- Calibrated ink model (`--ink-model realism`, default): striations, skips, flow variation,
  blobs and overlap darkening, composited in linear light at 600 dpi.
- Phone photo surfaces: `--photo a4` (loose white sheet on a desk, default) and
  `--photo notebook` (spiral grid pad), sharing one camera pipeline calibrated on a real photo.
- Human-error pass on the laid-out page (`--humanize`): size and baseline drift, retouched letters.
- Word cache: re-rendering the same text with other pens, paper or photo settings reuses the
  generated words (`--no-cache` to disable).
- Speed: `--fast` draft mode, the OCR image encoder in ONNX Runtime when installed, skipped
  word reads and best-of-N candidates for stubborn words.
- Word bank: words that passed the read-back are reused across runs, shared by `--fast` and
  full runs (on in the CLI, off in the API; `--no-bank` to disable).
- Hand-ruled page borders and margin lines (`--border`, `--border-inset`, `--border-header`).
- `ductus charset`: trace your own capitals, digits and symbols from a photo of a character
  sheet; they replace the template shapes.
- Read-back rejects `l`/`t` swaps (word cache version 32).
- Style profiles from photos: paper mask, blob removal, rotation by OCR confidence, spectral
  grid period, line chaining with dots attached, and steadier pitch, slope and margin measures.
- Realism switches for pressure, skips, blobs, pitch and stroke width (off by default).
- Blind test: photo-matched run in the writer's own profile with logistic, CNN and fine-tuned
  ResNet-18 detectors (98.5% on 3 real pages), `scripts/blind_iter.py` and
  `blind_test.py --strong`.
- Docs: [ROADMAP_V2.md](docs/ROADMAP_V2.md).

## 0.1.0 - 2026-11-26

First public version.

- One-shot line diffusion engine (DiffBrush, ICCV 2025) wrapped for CPU inference, 25 DDIM steps.
- Carrier-line synthesis: every word is written inside a normal-length line, then cut out,
  so short inputs, capitals and digits stay in the model's training regime.
- OCR read-back with TrOCR and word alignment; strict for neat output, loose for personal styles.
- Notebook layouts: headings with rules, `Term :: meaning` definitions with arrows, notes,
  numbered and bulleted lists, ticks and crosses, strike-throughs and corrections,
  fractions, square roots, sigma, superscripts, tables with ruled columns, circled answers.
- Human layout model: baseline drift, wandering margins, gap and size jitter, pressure field.
- Paper: white A4 (default), ruled, 5 mm grid; optional phone-photo look.
- Output: 300 dpi PNG, A4 PDF, vector SVG and animated SVG.
- `ductus style`: personal style profile from phone photos (rotation, deskew, grid removal,
  line segmentation, layout statistics).
- Five built-in styles rendered from the 2016-era RNN as one-shot references.
