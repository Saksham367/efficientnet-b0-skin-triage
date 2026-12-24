# Data Audit — Paper 05
- **SCIN** (Ward et al., JAMA Netw Open 2024; SCIN Data Use License, not CC BY).
  - Inclusion: cases whose highest-weighted dermatologist condition is eczema or psoriasis and is untied.
  - Cohort: 433 cases and 963 images: eczema 368 cases (828 images), psoriasis 65 cases (135 images).
- **Leakage:** dHash (Hamming ≤ 4) found 39 near-duplicate cross-case pairs, giving 405 groups. StratifiedGroupKFold with 5 folds (test 85–89 cases per fold) and an inner group-disjoint validation split (69–71 cases).
- **Skin type** (cases): FST I 40, II 163, III 119, IV 55, V 31, VI 4, unknown 21.
- **External:** 106 Fitzpatrick17k images still reachable (psoriasis 104, eczema 2). Only psoriasis sensitivity is analysed externally.
- **Overlap with Papers 01, 03 and 04:** the same SCIN eczema/psoriasis cases appear there. The question here (architecture efficiency and deployment) differs. This must be disclosed in the cover letter.
