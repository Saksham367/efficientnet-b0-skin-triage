# Research questions — Paper 05
- RQ1: Is EfficientNet-B0 non-inferior to ResNet-50 for case-level AUROC (margin 0.05) when both are trained with the same recipe and splits?
- RQ2: How do the four architectures compare in sensitivity, specificity and balanced accuracy at a validation-selected triage operating point (≥ 0.90 validation sensitivity)?
- RQ3: What do the models cost on a CPU (parameters, MACs, file size, latency, peak memory), and how much does static INT8 quantisation change size, latency and accuracy?
- RQ4: Are the models calibrated? Does temperature scaling help? Does abstaining on low-confidence cases improve the accuracy of the cases that are kept?
- RQ5: How robust are the models to acquisition perturbations, across skin types, and on external clinical images?
