"""Write the submission documents of Paper 05 (Markdown) and convert them to Word with _TOOLS/md_to_docx.py."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "_TOOLS")
TITLE = ("How much accuracy does a compact network trade for on-device speed? EfficientNet-B0 versus MobileNetV3, ResNet-50 and VGG-16 for "
         "eczema–psoriasis triage, with INT8 deployment on a laptop CPU")

docs = {
"COVER_LETTER.md": f"""[Date]

Editor-in-Chief
*Computer Methods and Programs in Biomedicine*

Dear Editor,

We submit our manuscript, **"{TITLE}"**, for consideration as a research paper.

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
""",
"TITLE_PAGE.md": f"""# Title page

**Title:** {TITLE}

**Authors:** [Author 1]^1*, [Author 2]^1 — AUTHOR INPUT REQUIRED

^1 [Affiliation, city, country]

\\* Corresponding author: [name, postal address, email, ORCID]
""",
"HIGHLIGHTS.md": """# Highlights

- Four CNNs compared for eczema–psoriasis triage under one leakage-safe protocol
- EfficientNet-B0 had the lowest AUROC and was not non-inferior to ResNet-50
- Standard INT8 quantisation cut EfficientNet-B0 to near-chance AUROC
- VGG-16 survived INT8; compact mobile networks did not
- Latency, memory and size measured on a named laptop CPU, not quoted
""",
"DATA_AVAILABILITY.md": "# Data availability\nSCIN (Google Research, SCIN Data Use License) and Fitzpatrick17k are public. Fold assignments, per-case predictions, ONNX models (fp32/INT8) and all result files are in `11_SUPPLEMENTARY/DATA/` or will be deposited at [repository URL to be added].\n",
"CODE_AVAILABILITY.md": "# Code availability\nAll code (`10_CODE/`) will be released at [repository URL to be added]. Run order: `13_REPRODUCIBILITY/RUN_INSTRUCTIONS.md`.\n",
"SUBMISSION_CHECKLIST.md": """# Submission Checklist — Paper 05 → Computer Methods and Programs in Biomedicine

| Item | File | Status |
|---|---|---|
| Manuscript PDF / Word | `09_MANUSCRIPT/FINAL_MANUSCRIPT.pdf/.docx` | ready |
| LaTeX source (elsarticle) | `09_MANUSCRIPT/LATEX/` | ready |
| Highlights | `12_SUBMISSION/HIGHLIGHTS.docx` | ready (≤ 85 characters each) |
| Supplementary material + data | `11_SUPPLEMENTARY/` | ready |
| Cover letter, title page | `12_SUBMISSION/` | **author input** |
| Declarations | in manuscript | **author input** |
| Data/code availability | `12_SUBMISSION/` | **repository URL needed** |
""",
}

if __name__ == "__main__":
    for name, text in docs.items():
        p = os.path.join(HERE, name)
        open(p, "w", encoding="utf-8").write(text)
        if name in ("COVER_LETTER.md", "TITLE_PAGE.md", "HIGHLIGHTS.md"):
            subprocess.run([sys.executable, os.path.join(TOOLS, "md_to_docx.py"), p, p[:-3] + ".docx"], check=True)
    for line in docs["HIGHLIGHTS.md"].splitlines():
        if line.startswith("- "):
            print(len(line) - 2)
