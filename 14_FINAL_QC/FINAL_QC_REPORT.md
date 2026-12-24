# Final QC Report — Paper 05 (EfficientNet-B0 vs MobileNetV3, ResNet-50, VGG-16; INT8 deployment)

Date: 2026-10-09. Target: Computer Methods and Programs in Biomedicine (Elsevier; SCIE).

## Build checks
| Item | Result |
|---|---|
| LaTeX (elsarticle) | 0 errors, 0 undefined references, 0 overfull boxes > 5 pt; 10 cosmetic BibTeX warnings (conference papers without pages) |
| Manuscript PDF | 17 pages; 4 figures, 3 tables |
| Manuscript DOCX | Rendered in Microsoft Word (11 pages); tables, figures and references present |
| Supplement | 4 pages; Tables S1–S6, Figs. S1–S2; data files |
| Abstract | 238 words, structured |
| Highlights | 5 bullets of at most 85 characters |
| Keywords | 6 |
| Main text | about 2,700 words (2,444 counted outside lists) |
| References | 35, all verified (35/35); all cited |

## Content checks
- All numbers were checked against `internal_metrics.csv`, `contrasts.csv`, `int8.csv`, `selective.csv`, `robustness.csv`, `subgroup_fst.csv`, `external.csv`, `latency.csv` and `model_complexity.csv`.
- Corrections made during writing:
  - the size reduction is 3.3–4.0-fold (not "about 3.5");
  - dynamic quantisation was 3.1 and 3.5 times slower (not "three times");
  - "ORT faster than PyTorch" was restricted to fp32;
  - the abstention mechanism is now stated with the measured retained prevalence and sensitivity;
  - the unverified "mains power" claim was replaced by a recorded power state (all 96 benchmark runs were plugged in).
- The INT8 variants beyond the pre-specified MinMax are disclosed as added after a smoke test on training images.
- The source-draft numbers (91.1 %, 97 %, 125 ms, 5.3 M, 22 MB) appear only where they are explicitly called non-reproducible, and the 5.3 M parameter count is explained.

## Benchmark integrity
- The benchmark ran after training and evaluation finished. The P05 evaluation held the workspace CPU lock and released it before the benchmark started.
- For about 20 s during the benchmark, figure and table scripts ran concurrently. Each configuration was measured three times in random order and the median is reported. Repetition spreads were small (for example, EfficientNet-B0 ORT fp32 1T: 12.6–12.8 ms).

## Pending author inputs
Authors, affiliations, CRediT, funding, competing interests, repository URL, reviewers.

**QC verdict: PASS** (pending author inputs).
