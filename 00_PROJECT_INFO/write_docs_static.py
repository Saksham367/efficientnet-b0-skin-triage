"""Write the static project, audit and journal documents of Paper 05 (run from the paper folder)."""
import os

docs = {
"00_PROJECT_INFO/PROJECT_OVERVIEW.md": """# Project Overview — Paper 05

**Working title:** How much accuracy does a compact network trade for on-device speed? EfficientNet-B0 versus MobileNetV3, ResNet-50 and VGG-16 for eczema–psoriasis triage in consumer photographs, with INT8 deployment on a laptop CPU.

**Source draft:** `5_EfficientNet_B0_Extended_Research_Paper.docx` (about 11,900 words; protocol-style; no data, code or device measurements).

**What was done here**
1. Built an eczema vs psoriasis cohort from SCIN (433 cases, 963 images; 405 near-duplicate groups), with 5 group-disjoint outer folds and inner validation, plus an external Fitzpatrick17k psoriasis set (104 images).
2. Fine-tuned EfficientNet-B0, MobileNetV3-Large, ResNet-50 and VGG-16 with one shared recipe: 5 folds × 2 seeds on an Intel Arc GPU.
3. Evaluated AUROC, sensitivity, specificity and balanced accuracy at two pre-specified operating points; calibration before and after temperature scaling; selective prediction; robustness to 7 perturbations; Fitzpatrick skin type; external sensitivity.
4. Exported every seed-0 model to ONNX and applied static INT8 post-training quantisation. Measured accuracy after quantisation, model size, MACs, single-image latency and peak memory on the CPU (1 and 4 threads).
""",
"00_PROJECT_INFO/STUDY_TYPE.md": "# Study type — Paper 05\nOriginal research; retrospective diagnostic-model development and comparison on public data (SCIN; Fitzpatrick17k external), with a laboratory deployment benchmark. Not a clinical or prospective study. No human-participant contact; de-identified public data under their licences.\n",
"00_PROJECT_INFO/RESEARCH_QUESTIONS.md": """# Research questions — Paper 05
- RQ1: Is EfficientNet-B0 non-inferior to ResNet-50 for case-level AUROC (margin 0.05) when both are trained with the same recipe and splits?
- RQ2: How do the four architectures compare in sensitivity, specificity and balanced accuracy at a validation-selected triage operating point (≥ 0.90 validation sensitivity)?
- RQ3: What do the models cost on a CPU (parameters, MACs, file size, latency, peak memory), and how much does static INT8 quantisation change size, latency and accuracy?
- RQ4: Are the models calibrated? Does temperature scaling help? Does abstaining on low-confidence cases improve the accuracy of the cases that are kept?
- RQ5: How robust are the models to acquisition perturbations, across skin types, and on external clinical images?
""",
"00_PROJECT_INFO/HYPOTHESES.md": """# Hypotheses — Paper 05 (fixed before training; from the draft's claims)
- H1 (draft): EfficientNet-B0 retains the accuracy of larger networks. Tested as non-inferiority to ResNet-50 on AUROC (margin 0.05) and as Holm-adjusted paired differences against MobileNetV3-Large, ResNet-50 and VGG-16.
- H2 (draft): EfficientNet-B0 is much cheaper than ResNet-50 and VGG-16 on a CPU (latency, memory, size).
- H3 (draft): INT8 quantisation reduces size and latency with a negligible accuracy loss (|ΔAUROC| < 0.02).
- H4 (draft): Performance is lower for darker skin types and under acquisition perturbations.
- Primary metric: case-level AUROC. Secondary: balanced accuracy and sensitivity at the operating points; Brier score/ECE.
""",
"00_PROJECT_INFO/RESEARCH_OBJECTIVES.md": "# Objectives — Paper 05\nQuantify the accuracy–efficiency trade-off of four CNNs for eczema–psoriasis triage under leakage-safe cross-validation. Measure deployment cost and INT8 effects on a real CPU. Report calibration, abstention, robustness, skin-type and external results. Report draft claims only when they are reproduced.\n",
"00_PROJECT_INFO/CONTRIBUTIONS.md": "# Contributions — Paper 05\n1. A matched-recipe comparison of four CNNs, from 3 to 138 million parameters, with group-disjoint cross-validation, two seeds and a non-inferiority analysis.\n2. Measured (not quoted) CPU deployment costs in three runtimes, with INT8 accuracy evaluated across all five folds.\n3. Calibration, selective prediction, robustness, skin-type and external analyses, all reported with uncertainty.\n4. Open code. Every number is traceable to result files.\n",
"00_PROJECT_INFO/AUTHOR_INFORMATION.md": "# Author information — Paper 05\nPending author input: names, affiliations, ORCID, corresponding author, CRediT roles, funding, competing interests. Placeholders `[Author 1]`, `[Affiliation]` are used in the manuscript.\n",
"01_RESEARCH_AUDIT/RESEARCH_AUDIT.md": """# Research Audit — Paper 05 (EfficientNet-B0 for edge triage)

Source: `5_EfficientNet_B0_Extended_Research_Paper.docx` (about 11,900 words). Audited 2026-10-08.

| Draft claim | Status | Decision |
|---|---|---|
| EfficientNet-B0 91.10 % accuracy, 97.0 % recall, 125 ms CPU; ResNet-50 92.30 %/340 ms; VGG-16 88.50 %/850 ms; 5.3 M / 25.6 M / 138 M parameters; ~22 / 98 / 528 MB | No dataset, split, device or code. The draft itself labels these values "provisional" | **Not used.** Accuracy, latency, size and memory are re-measured here. Parameter counts are architectural facts and are re-computed from the models |
| Energy consumption | No power meter available. Software energy counters are not reliable on this Windows laptop | **Not measured**; stated as a limitation |
| Federated learning, IoMT architecture, ARU-Net/Swin-ViT integration, continual learning | Conceptual; no experiments possible here | **Out of scope**; mentioned only as future work |
| Patient-level split, class weighting, calibration, abstention, skin-tone and acquisition robustness, INT8 quantisation, CPU benchmarking | Sound | **Implemented** |
| Dataset | Not specified | SCIN eczema/psoriasis (development) and Fitzpatrick17k psoriasis (external) |
| References | Generic numbered list without verifiable details | Replaced by a verified set (35/35) |
""",
"01_RESEARCH_AUDIT/DATA_AUDIT.md": """# Data Audit — Paper 05
- **SCIN** (Ward et al., JAMA Netw Open 2024; SCIN Data Use License, not CC BY).
  - Inclusion: cases whose highest-weighted dermatologist condition is eczema or psoriasis and is untied.
  - Cohort: 433 cases and 963 images: eczema 368 cases (828 images), psoriasis 65 cases (135 images).
- **Leakage:** dHash (Hamming ≤ 4) found 39 near-duplicate cross-case pairs, giving 405 groups. StratifiedGroupKFold with 5 folds (test 85–89 cases per fold) and an inner group-disjoint validation split (69–71 cases).
- **Skin type** (cases): FST I 40, II 163, III 119, IV 55, V 31, VI 4, unknown 21.
- **External:** 106 Fitzpatrick17k images still reachable (psoriasis 104, eczema 2). Only psoriasis sensitivity is analysed externally.
- **Overlap with Papers 01, 03 and 04:** the same SCIN eczema/psoriasis cases appear there. The question here (architecture efficiency and deployment) differs. This must be disclosed in the cover letter.
""",
"03_JOURNAL/JOURNAL_SELECTION.md": """# Journal Selection — Paper 05

**Selected: Computer Methods and Programs in Biomedicine** (Elsevier). Indexed in SCIE and Scopus.

| Check | Result (2026-10-08) |
|---|---|
| Indexing | SCIE-indexed Elsevier journal with a Journal Impact Factor; also in Scopus/MEDLINE |
| Scope fit | Computing methodology and software in biomedicine, including deployment and evaluation of models. A measured CPU/INT8 deployment benchmark fits the scope |
| Legitimacy | Long-standing Elsevier title; not on predatory lists |
| Distinct from the other papers | Yes: 01 J Biomed Inform; 02 Front Med; 03 J Imaging Inform Med; 04 Skin Res Technol |

The guide-for-authors items below must be re-checked on the live page at submission; automated access to Elsevier guide pages is blocked.
""",
"03_JOURNAL/JOURNAL_REQUIREMENTS.md": """# CMPB requirements (to verify on the live guide for authors at submission)
| Item | Requirement as understood | Manuscript |
|---|---|---|
| Article type | Research paper | yes |
| Abstract | Structured: Background and Objective; Methods; Results; Conclusions | followed (≤ 350 words) |
| Highlights | 3–5 bullets, ≤ 85 characters each | `12_SUBMISSION/HIGHLIGHTS.md` |
| Keywords | up to 6–7 | 6 |
| Format | elsarticle LaTeX accepted; numbered references | elsarticle, numbered |
| Statements | CRediT, declaration of competing interest, funding, data availability, generative-AI declaration | included |
""",
"03_JOURNAL/BACKUP_JOURNALS.md": "# Backup journals — Paper 05\n1. International Journal of Medical Informatics (Elsevier, SCIE)\n2. Health Informatics Journal (SAGE, SCIE)\n3. Diagnostics (MDPI, SCIE). Check the APC.\n",
"03_JOURNAL/SUBMISSION_STRATEGY.md": "# Submission strategy — Paper 05\nSubmit to CMPB as a research paper. Emphasise the measured, reproducible deployment benchmark and the negative or neutral findings, and avoid clinical-efficacy claims. Disclose cohort overlap with the companion papers in the cover letter.\n",
}

if __name__ == "__main__":
    for p, t in docs.items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w", encoding="utf-8").write(t)
    print("wrote", len(docs))
