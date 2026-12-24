[Date]

Editor-in-Chief
*Computer Methods and Programs in Biomedicine*

Dear Editor,

We submit our manuscript, **"How much accuracy does a compact network trade for on-device speed? EfficientNet-B0 versus MobileNetV3, ResNet-50 and VGG-16 for eczema–psoriasis triage, with INT8 deployment on a laptop CPU"**, for consideration as a research paper.

EfficientNet-B0 is widely proposed for on-device skin-disease triage on the grounds that it keeps the accuracy of larger networks at a fraction of the cost. We tested this claim with:
- one training recipe for four CNNs;
- leakage-safe cross-validation on consumer photographs of eczema and psoriasis;
- external testing;
- a measured deployment benchmark (ONNX fp32 and three INT8 variants, latency and memory at one and four threads on a named laptop CPU).

The main findings are:
- EfficientNet-B0 had the lowest AUROC and was not non-inferior to ResNet-50.
- Standard INT8 post-training quantisation reduced it to near-chance performance and also degraded MobileNetV3 and ResNet-50, whereas VGG-16 was unaffected.
- A validation-selected triage threshold was needed to obtain clinically useful sensitivity.

We believe the measured, reproducible deployment evaluation and its cautionary results fit the journal's focus on computing methods for biomedicine. Code, ONNX models and per-case predictions will be released.

The manuscript has not been published and is not under consideration elsewhere. The same public SCIN eczema/psoriasis cohort is used in separate manuscripts by the authors that address different questions (multimodal fusion, diffusion augmentation); no text or results are shared. The use of an AI assistant is declared.

Suggested reviewers: [AUTHOR INPUT REQUIRED]

Sincerely,
[Corresponding author name, affiliation, email — AUTHOR INPUT REQUIRED]
