# Project Overview — Paper 05

**Working title:** How much accuracy does a compact network trade for on-device speed? EfficientNet-B0 versus MobileNetV3, ResNet-50 and VGG-16 for eczema–psoriasis triage in consumer photographs, with INT8 deployment on a laptop CPU.

**Source draft:** `5_EfficientNet_B0_Extended_Research_Paper.docx` (about 11,900 words; protocol-style; no data, code or device measurements).

**What was done here**
1. Built an eczema vs psoriasis cohort from SCIN (433 cases, 963 images; 405 near-duplicate groups), with 5 group-disjoint outer folds and inner validation, plus an external Fitzpatrick17k psoriasis set (104 images).
2. Fine-tuned EfficientNet-B0, MobileNetV3-Large, ResNet-50 and VGG-16 with one shared recipe: 5 folds × 2 seeds on an Intel Arc GPU.
3. Evaluated AUROC, sensitivity, specificity and balanced accuracy at two pre-specified operating points; calibration before and after temperature scaling; selective prediction; robustness to 7 perturbations; Fitzpatrick skin type; external sensitivity.
4. Exported every seed-0 model to ONNX and applied static INT8 post-training quantisation. Measured accuracy after quantisation, model size, MACs, single-image latency and peak memory on the CPU (1 and 4 threads).
