# Related tools: what was read, what was taken, what was not

Read on 4 December 2026 for the v2 work. Licences are as shown on each repository page that day.
Only ideas are used. No code from any of these projects is copied into ductus.

## valleysonata/noted (MIT, 0.1.0)

[noted](https://github.com/valleysonata/noted) is a Codex and Claude Code skill plus a small Node CLI.
It is not a handwriting model; its README says so.

How it works:

1. An image model (OpenAI `images/edits`, with the writer's sample as the reference) draws the
   handwritten page. The prompt asks for the sample's letter forms, spacing and pen weight.
2. A vision model reads the finished image back. The CLI writes the PDF only if the text matches
   the source, ignoring line wrapping; the skill repeats the draw for sections that drift.
3. For the skill's vector path (`skills/noted/scripts`) the accepted page image is traced: row
   centres are given by hand, marching squares with interpolated crossings finds every ink outline,
   each outline goes to a row, and the rows are re-laid on ruled paper (34 rules at 25.18 pt) as
   closed cubic paths with even-odd fill and a thin round outline.
4. Small repeatable variation is added per row (scale, lean, baseline, height, from low-frequency
   sine terms seeded by source and row), and long thin horizontal strokes (fraction bars) are
   straightened by 85% so they do not wobble with the rest.
5. Test suite with a synthetic fixture, byte-identical output for the same input, PDF offset checks,
   and `check-pdf` which rasterises and hashes the pages. Metadata says `Producer (noted)` with real time.

What it does not have: its own model, a style profile, OCR per word, a layout engine (rows are
supplied), pen or ink models, paper other than ruled, a detector test, any measured number.

### Gap list: what noted does that ductus did not

| # | noted | ductus 1.0.0 | Taken in this branch? |
|---|---|---|---|
| 1 | Baselines sit on the printed rules; rule pitch and baseline offset are paper parameters | Rules were drawn under writing laid out on its own grid (median 1.7 mm off the nearest rule) | Yes: `--snap` ([GUIDE](GUIDE.md#writing-on-the-rules)) |
| 2 | Vector PDF: outlines plus real rule lines, small file | Raster PDF only; `--svg` traces words but not the pen-width or paper | Yes: `--vector-pdf` |
| 3 | Reads the finished page back and refuses to ship on a mismatch | Words are checked before layout; the finished page was never read | Yes: `ductus check` (reports, exits 1 above a limit; does not delete anything) |
| 4 | Honest PDF metadata, real timestamps, same input gives same bytes | reportlab defaults (producer "ReportLab"), random ids | Yes: producer, title, author, `--reproducible-pdf` |
| 5 | Low-frequency warps of lean, height and baseline inside a line | Per-word jitter plus a slow baseline walk; no continuous warp inside a word | No: needs the blind test to judge it, see below |
| 6 | Straightens long thin strokes | Ruled and fraction marks are drawn as pen marks already | No gap |
| 7 | Input hardening in the CLI (size limit, regular files only) | Not needed: ductus reads text it is given, and runs locally | No |
| 8 | Prompt-level continuation of the sample's hand under existing ink | Reference lines from a profile | No: different engine |

## Other sources looked at

| Source | What it is | Licence | Use here |
|---|---|---|---|
| [DiffusionPen](https://github.com/koninik/DiffusionPen) (ECCV 2024), weights and IAM data on [Hugging Face](https://huggingface.co/konnik/DiffusionPen) | Few-shot (5 samples) style diffusion with a metric-learning style encoder | MIT code; IAM data is non-commercial research only | Candidate second engine and a better style encoder for `ductus style`; not wired in. Needs a GPU to be worth it |
| [One-DM](https://github.com/dailenson/one-dm) (ECCV 2024) | One-shot diffusion word writer; high-frequency style input | MIT; weights on Google Drive | Same family as DiffBrush, which ductus already uses |
| [DiffBrush](https://github.com/dailenson/DiffBrush) (ICCV 2025) | Text-line diffusion; ductus' diffusion engine | MIT | Already used |
| [WordStylist](https://github.com/koninik/WordStylist) (ICDAR 2023) | Word-level latent diffusion with writer-class styles | MIT | Idea only (class-index styles) |
| [HWT](https://github.com/ankanbhunia/Handwriting-Transformers) (ICCV 2021), [VATr](https://github.com/aimagelab/VATr) (CVPR 2023) | Transformer styled generation | MIT | Idea only; both write 64 px words and need IAM |
| [VATr++](https://github.com/EDM-Research/VATr-pp) | VATr with attached punctuation in the style set | No licence shown on the repo; paper CC BY-NC-ND | Not used |
| [HiGAN+](https://github.com/ganji15/HiGANplus) | GAN with disentangled style | Academic research only | Not used |
| IAM Handwriting Database | Training data behind most of the above | Non-commercial research | Ductus uses only 3 IAM test writers as a proxy detector set, and does not redistribute it |
| [deepan-alve/handwriting](https://github.com/deepan-alve/handwriting), [handtext](https://github.com/nerdapplabs/handtext), [text2scribble](https://github.com/RishiBuilds/text2scribble), [Text-to-Handwriting-converter](https://github.com/spearb0lt/Text-to-Handwriting-converter) | Font-based browser or Streamlit tools | MIT | Ideas for markup and paper: highlighter, checkboxes, quote bars, legal-pad and dot paper, hand-sketched boxes. Not taken in this branch; listed in [ROADMAP_V2.md](ROADMAP_V2.md) |

None of these tools reports a detector test. noted reports none either; its README shows one
side-by-side image from one run.

## Measured in this branch

Same text (`examples/definitions.txt`, notes mode, `--fast`, seed 3), default writer, on a shared
8-core CPU. One page each, so these are indications, not tests.

**Rules.** [`scripts/snap_metric.py`](../scripts/snap_metric.py): distance from each word's baseline
to the nearest text-line rule, same seed, only the layout differs.

| Paper | `--snap` | Words | Median distance | 95th percentile | Within 0.5 mm of a rule |
|---|---|---|---|---|---|
| ruled | off (1.0.0) | 84 | 1.66 mm | 3.47 mm | 14.3% |
| ruled | on (default for ruled) | 84 | 0.37 mm | 0.80 mm | 72.6% |
| grid | off (1.0.0) | 84 | 1.72 mm | 4.10 mm | 7.1% |
| grid | on (opt-in) | 84 | 0.49 mm | 0.95 mm | 51.2% |

![The same text on ruled paper with the 1.0.0 layout and with the writing on the rules](assets/snap_compare.jpg)

Both pages are default-style output (the plain RNN writer, no personal profile) of `examples/definitions.txt`.

On snapped ruled paper the writing is also 9% smaller (x-height 2.56 mm instead of 2.8 mm) so that
ascenders and descenders fit in 8 mm. The residual offset is on purpose: a pen sits just above the
rule (about 0.11 x-heights, more when `--look messy`).

**Vector PDF.** [`scripts/vector_compare.py`](../scripts/vector_compare.py) on the ruled page above:
raster PDF 5.4 MB, vector PDF 0.57 MB (about a tenth); mean absolute pixel difference against the
300 dpi picture 2.8 of 255; ink-mask overlap (IoU) 0.79. The overlap is low because the raster ink
model draws striations and skips inside strokes that one filled outline cannot hold.

**Page read-back.** `ductus check` on the finished pages, TrOCR base, normalised CER over the page
(lower is better):

| Page | CER | Words found / expected |
|---|---|---|
| 1.0.0 layout, ruled paper | 0.179 | 94 / 83 |
| 2.0 layout, writing on the rules | 0.200 | 91 / 83 |
| same page as vector PDF, rendered again | 0.231 | 91 / 83 |

These differences are inside what one page can show; no gain or loss in legibility is claimed. The
word cutter was tuned on this one page (the gap was lowered to 0.75 x-heights); other hands may need
another gap. Marks such as arrows read as noise, and merged or split words count as errors.

**Blind test.** Not re-run, and no change is claimed. The detectors in
[BLIND_TEST.md](BLIND_TEST.md) look at line crops from which the grid or rules have been removed, so
where the baseline sits relative to the paper is invisible to them. The new features change the
page, not the strokes. The 1.0.0 numbers (logistic 91.3%, small CNN 69.9%, ResNet-18 98.5%) stand.
