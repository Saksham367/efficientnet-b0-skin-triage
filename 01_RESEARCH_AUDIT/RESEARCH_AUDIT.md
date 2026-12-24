# Research Audit — Paper 05 (EfficientNet-B0 for edge triage)

Source: `5_EfficientNet_B0_Extended_Research_Paper.docx` (about 11,900 words). Audited 2026-10-08.

| Draft claim | Status | Decision |
|---|---|---|
| EfficientNet-B0 91.10 % accuracy, 97.0 % recall, 125 ms CPU; ResNet-50 92.30 %/340 ms; VGG-16 88.50 %/850 ms; 5.3 M / 25.6 M / 138 M parameters; ~22 / 98 / 528 MB | No dataset, split, device or code. The draft itself labels these values "provisional" | **Not used.** Accuracy, latency, size and memory are re-measured here. Parameter counts are architectural facts and are re-computed from the models |
| Energy consumption | No power meter available. Software energy counters are not reliable on this Windows laptop | **Not measured**; stated as a limitation |
| Federated learning, IoMT architecture, ARU-Net/Swin-ViT integration, continual learning | Conceptual; no experiments possible here | **Out of scope**; mentioned only as future work |
| Patient-level split, class weighting, calibration, abstention, skin-tone and acquisition robustness, INT8 quantisation, CPU benchmarking | Sound | **Implemented** |
| Dataset | Not specified | SCIN eczema/psoriasis (development) and Fitzpatrick17k psoriasis (external) |
| References | Generic numbered list without verifiable details | Replaced by a verified set (35/35) |
