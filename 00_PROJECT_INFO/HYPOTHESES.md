# Hypotheses — Paper 05 (fixed before training; from the draft's claims)
- H1 (draft): EfficientNet-B0 retains the accuracy of larger networks. Tested as non-inferiority to ResNet-50 on AUROC (margin 0.05) and as Holm-adjusted paired differences against MobileNetV3-Large, ResNet-50 and VGG-16.
- H2 (draft): EfficientNet-B0 is much cheaper than ResNet-50 and VGG-16 on a CPU (latency, memory, size).
- H3 (draft): INT8 quantisation reduces size and latency with a negligible accuracy loss (|ΔAUROC| < 0.02).
- H4 (draft): Performance is lower for darker skin types and under acquisition perturbations.
- Primary metric: case-level AUROC. Secondary: balanced accuracy and sensitivity at the operating points; Brier score/ECE.
