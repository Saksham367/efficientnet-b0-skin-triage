# Reproducibility — Paper 05

- Hardware: Intel Core Ultra 9 185H laptop with integrated Intel Arc GPU; Windows 11; benchmark on mains power (recorded per run).
- Environments: see requirements.txt (main, CPU) and requirements_xpu.txt (training).
- Compute: 40 training runs, 4.3 h total training time on the XPU; ONNX export and INT8 evaluation about 22 min; benchmark 20 min (96 runs).
- Determinism: seeds fixed (RUN_INSTRUCTIONS.md); GPU training is not bit-wise deterministic; ONNX Runtime inference on CPU is deterministic for a given build.
- Artefacts: seed-0 weights of all folds (04_EXPERIMENTS/MODELS/), ONNX fp32 and INT8 models (MODELS/onnx/), raw logits (05_RESULTS/RAW_RESULTS/).
