# Run Instructions — Paper 05 (from `10_CODE/`)

Environments (Python 3.14.3, Windows 11):
- **main** (`requirements.txt`, CPU): dataset, evaluation, ONNX export/INT8, benchmark, figures, tables.
- **xpu** (`requirements_xpu.txt`): training.

1. **Data:** SCIN and Fitzpatrick17k images in `_PUBLIC_DATA_CACHE/` (see Paper 04, step 1).
2. **Dataset:** `python preprocessing/build_dataset.py`. This writes the cohort, near-duplicate groups, folds, 224 px arrays and the external set.
3. **Training (xpu):** `powershell -File experiments/run_all.ps1`. This runs 4 architectures × 5 folds × 2 seeds; seed-0 weights are saved.
4. **ONNX export and INT8 (main):** `python evaluation/edge_export.py`. This produces the fp32 ONNX model and three INT8 variants per fold, plus their test-set predictions and model complexity.
5. **Evaluation:** `python evaluation/evaluate.py`.
6. **Benchmark** (idle machine; waits for `_TOOLS/CPU_BUSY*.lock`): `python evaluation/edge_benchmark.py`. It runs 96 configurations in separate processes and records the power source.
7. **Figures and tables:**
   - `python figure_generation/make_figures.py`
   - `python table_generation/make_tables.py`
8. **Manuscript:** `python ../../_TOOLS/build_manuscript.py .. --csl elsevier-vancouver`.

Seeds:
- outer folds: 0;
- inner splits: 100 + k;
- training: 1000·k + s;
- INT8 calibration sample: 0;
- benchmark order: 0;
- bootstrap: 2026.
