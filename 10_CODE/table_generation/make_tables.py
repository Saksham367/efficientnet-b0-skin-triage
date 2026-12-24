"""LaTeX tables for Paper 05 generated from 05_RESULTS (no hand-typed result numbers).
table2_accuracy    AUROC, AUPRC, sensitivity/specificity/balanced accuracy at 0.5 and at the triage threshold (95% CI)
table3_deploy      parameters, GMACs, sizes, CPU latency (1 and 4 threads; PyTorch, ORT fp32, ORT INT8 static/dynamic), peak memory
table4_compare     EfficientNet-B0 minus each comparator (AUROC, balanced accuracy), Holm p, non-inferiority vs ResNet-50
tableS1_calib      Brier and ECE before/after temperature scaling
tableS2_int8       INT8 variants: AUROC, delta vs fp32 (CI), agreement, mean |delta p|
tableS3_robust     AUROC and triage sensitivity under perturbations
tableS4_fst        skin-type subgroups
tableS5_external   external psoriasis sensitivity
tableS6_hparams    fixed settings
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import ARCHS, ARCH_LABEL, PAPER_DIR, STATS, VERIFIED

OUT = os.path.join(PAPER_DIR, "07_TABLES", "FINAL"); os.makedirs(OUT, exist_ok=True)
NL = " \\\\\n"


def w(name, body):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(body)


def head(cols, spec, size="\\footnotesize"):
    return f"{size}\n\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep\\fill}}{spec}@{{}}}}\n\\toprule\n" + " & ".join(cols) + NL + "\\midrule\n"


def tail(note):
    return "\\bottomrule\n\\end{tabular*}\n\n\\smallskip\n{\\footnotesize " + note + "\\par}\n"


def t2():
    r = pd.read_csv(os.path.join(VERIFIED, "internal_metrics.csv"))
    mets = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("sens_05", "Sens. 0.5"), ("spec_05", "Spec. 0.5"), ("bacc_05", "BAcc 0.5"),
            ("sens_tri", "Sens. triage"), ("spec_tri", "Spec. triage")]
    # transposed layout (metrics as rows, architectures as columns) so that the table fits the preprint width
    body = head(["Metric"] + [ARCH_LABEL[a] for a in ARCHS], "l" + "c" * len(ARCHS), "\\scriptsize")
    for m, lab in mets:
        cells = []
        for a in ARCHS:
            g = r[(r.arch == a) & (r.metric == m)].iloc[0]
            cells.append(f"{g['mean']:.3f} ({g.ci_low:.3f}--{g.ci_high:.3f})")
        body += lab + " & " + " & ".join(cells) + NL
    n, npos = int(r.n_cases.iloc[0]), int(r.n_pos.iloc[0])
    w("table2_accuracy.tex", body + tail(f"Pooled internal test folds ({n} cases, {npos} psoriasis); mean over two seeds with 95\\% case-level bootstrap CI. "
                                         "Sens./Spec., sensitivity/specificity for psoriasis; BAcc, balanced accuracy. Threshold 0.5 (class-weighted training) "
                                         "or triage threshold: per fold, the highest threshold reaching $\\ge$0.90 sensitivity on inner-validation cases."))


def t3():
    cx = pd.read_csv(os.path.join(STATS, "model_complexity.csv")).set_index("arch")
    lat = pd.read_csv(os.path.join(STATS, "latency.csv"))
    L = lat.groupby(["arch", "runtime", "threads"]).agg(ms=("median_ms", "median"), mem=("peak_MB", "median")).reset_index()
    q = pd.read_csv(os.path.join(VERIFIED, "int8.csv"))
    def ms(a, rt, t):
        x = L[(L.arch == a) & (L.runtime == rt) & (L.threads == t)]
        return f"{x.ms.item():.1f}" if len(x) else "--"

    def mem(a, rt):
        return f"{L[(L.arch == a) & (L.runtime == rt) & (L.threads == 1)].mem.item():.0f}"
    qq = lambda a, col: q[(q.arch == a) & (q.variant == "int8")][col].item()
    rows = [("Parameters (M)", lambda a: f"{cx.loc[a, 'params_M']:.2f}"), ("GMACs per image", lambda a: f"{cx.loc[a, 'gmacs']:.2f}"),
            ("ONNX size fp32 / INT8 (MB)", lambda a: f"{cx.loc[a, 'onnx_fp32_MB']:.1f} / {cx.loc[a, 'onnx_int8_MB']:.1f}"),
            ("PyTorch fp32, 1T (ms)", lambda a: ms(a, "torch_fp32", 1)), ("ORT fp32, 1T (ms)", lambda a: ms(a, "ort_fp32", 1)),
            ("ORT INT8, 1T (ms)", lambda a: ms(a, "ort_int8", 1)), ("ORT fp32, 4T (ms)", lambda a: ms(a, "ort_fp32", 4)),
            ("ORT INT8, 4T (ms)", lambda a: ms(a, "ort_int8", 4)), ("Peak mem. fp32 / INT8 (MB)", lambda a: f"{mem(a, 'ort_fp32')} / {mem(a, 'ort_int8')}"),
            ("AUROC fp32 / INT8", lambda a: f"{qq(a, 'auroc_ort_fp32'):.3f} / {qq(a, 'auroc_int8'):.3f}")]
    body = head(["Measure"] + [ARCH_LABEL[a] for a in ARCHS], "l" + "c" * len(ARCHS), "\\scriptsize\n\\setlength{\\tabcolsep}{3pt}")
    for lab, fn in rows:
        body += lab + " & " + " & ".join(fn(a) for a in ARCHS) + NL
    w("table3_deploy.tex", body + tail("Latency: median per image (batch 1, 224 $\\times$ 224, preprocessing excluded) in ms on an Intel Core Ultra 9 185H laptop CPU; "
                                       "median of three repetitions of 100 timed runs; 1T/4T, one/four intra-op threads. ORT, ONNX Runtime 1.30. Peak memory, peak working set of the inference process "
                                       "(1 thread). INT8, static post-training quantisation (QDQ, MinMax calibration on 64 training images). "
                                       "AUROC: seed-0 models, five folds pooled."))


def t4():
    c = pd.read_csv(os.path.join(STATS, "contrasts.csv"))
    body = head(["Metric", "Comparator", "$\\Delta$", "95\\% CI", "$p_\\mathrm{Holm}$", "NI"], "llcccc", "\\scriptsize")
    lab = {"auroc": "AUROC", "bacc_05": "BAcc (0.5)", "bacc_tri": "BAcc (triage)"}
    for m in ["auroc", "bacc_05", "bacc_tri"]:
        for i, ref in enumerate(["mnv3l", "r50", "vgg16"]):
            x = c[(c.metric == m) & (c.reference == ref)].iloc[0]
            ni = "" if m != "auroc" else ("yes" if x["noninferior_margin_0.05"] in (True, 1.0, "True") else "no")
            body += (f"{lab[m] if i == 0 else ''} & {ARCH_LABEL[ref]} & {x.delta:+.3f} & ({x.ci_low:+.3f} to {x.ci_high:+.3f}) & {x.p_holm:.3f} & {ni}" + NL)
    w("table4_compare.tex", body + tail("$\\Delta$, EfficientNet-B0 minus comparator. Paired case-level bootstrap (2,000 resamples); Holm adjustment over the three "
                                        "comparators within each metric. BAcc, balanced accuracy. NI, non-inferiority of EfficientNet-B0 on AUROC (lower bound of "
                                        "the 95\\% CI of the difference above $-0.05$)."))


def s1():
    r = pd.read_csv(os.path.join(VERIFIED, "internal_metrics.csv"))
    body = head(["Model", "Brier", "ECE", "Brier (TS)", "ECE (TS)"], "lcccc")
    for a in ARCHS:
        g = r[r.arch == a].set_index("metric")
        body += ARCH_LABEL[a] + " & " + " & ".join(f"{g.loc[m, 'mean']:.3f} ({g.loc[m, 'ci_low']:.3f}--{g.loc[m, 'ci_high']:.3f})" for m in ["brier", "ece", "brier_ts", "ece_ts"]) + NL
    w("tableS1_calib.tex", body + tail("TS, temperature scaling fitted per fold-seed model on inner-validation image logits. ECE, expected calibration error (10 bins)."))


def s2():
    q = pd.read_csv(os.path.join(VERIFIED, "int8.csv"))
    lab = {"int8": "MinMax", "int8pct": "Percentile", "int8dyn": "dynamic"}
    body = head(["Model", "Variant", "AUROC fp32", "AUROC INT8", "$\\Delta$ (95\\% CI)", "Agree.", "$|\\Delta p|$", "BAcc"], "llcccccc", "\\scriptsize\n\\setlength{\\tabcolsep}{2pt}")
    for a in ARCHS:
        for i, v in enumerate(["int8", "int8pct", "int8dyn"]):
            x = q[(q.arch == a) & (q.variant == v)].iloc[0]
            body += (f"{ARCH_LABEL[a] if i == 0 else ''} & {lab[v]} & {x.auroc_ort_fp32:.3f} & {x.auroc_int8:.3f} & {x.delta_auroc:+.3f} ({x.delta_ci_low:+.3f} to {x.delta_ci_high:+.3f}) & "
                     f"{x.agreement:.3f} & {x.mean_abs_prob_diff:.3f} & {x.bacc_int8:.3f}" + NL)
    w("tableS2_int8.tex", body + tail("Seed-0 models of the five folds; case-level predictions pooled. MinMax and Percentile, static QDQ quantisation with that calibration; "
                                      "dynamic, dynamic quantisation. $|\\Delta p|$, mean absolute change of the psoriasis probability; BAcc, balanced accuracy of the INT8 model "
                                      "at 0.5. Agree., fraction of cases with the same predicted class (threshold 0.5) "
                                      "as the fp32 ONNX model. The Percentile and dynamic variants were added after a smoke test on training images showed degradation with "
                                      "the pre-specified MinMax variant."))


def s3():
    rb = pd.read_csv(os.path.join(VERIFIED, "robustness.csv"))
    perts = ["clean", "blur1", "blur2", "jpeg30", "jpeg10", "dark0.7", "bright1.3", "lowres112"]
    hdr = ["clean", "blur 1", "blur 2", "JPEG 30", "JPEG 10", "dark 0.7", "bright 1.3", "112 px"]
    body = head(["Model", "Metric"] + hdr, "ll" + "c" * len(perts), "\\scriptsize")
    for a in ARCHS:
        for i, (m, ml) in enumerate([("auroc", "AUROC"), ("sens_tri", "Sens. triage")]):
            body += f"{ARCH_LABEL[a] if i == 0 else ''} & {ml} & " + " & ".join(f"{rb[(rb.arch == a) & (rb.pert == p)][m].item():.3f}" for p in perts) + NL
    w("tableS3_robust.tex", body + tail("Pooled internal test folds, mean over two seeds; perturbations applied to test images at inference."))


def s4():
    s = pd.read_csv(os.path.join(VERIFIED, "subgroup_fst.csv"))
    body = head(["Model", "Group", "Cases (psoriasis)", "AUROC", "Sens. 0.5", "Spec. 0.5", "BAcc 0.5"], "llccccc")
    for a in ARCHS:
        for i, g in enumerate(["FST I-III", "FST IV-VI"]):
            x = s[(s.arch == a) & (s.group == g)].iloc[0]
            body += (f"{ARCH_LABEL[a] if i == 0 else ''} & {g.replace('-', '--')} & {x.n_cases} ({x.n_pos}) & {x.auroc:.3f} & {x.sens_05:.3f} & {x.spec_05:.3f} & {x.bacc_05:.3f}" + NL)
    w("tableS4_fst.tex", body + tail("Dermatologist-rated Fitzpatrick skin type of the internal test cases; mean over two seeds. Few psoriasis cases in FST IV--VI: estimates are imprecise."))


def s5():
    e = pd.read_csv(os.path.join(VERIFIED, "external.csv"))
    body = head(["Model", "Sens. 0.5", "Sens. triage", "Mean $p$", "Sens. 0.5, FST I--III", "Sens. 0.5, FST IV--VI"], "lccccc", "\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}")
    for a in ARCHS:
        g = e[e.arch == a].set_index("metric")
        f = lambda m: f"{g.loc[m, 'mean']:.3f} ({g.loc[m, 'ci_low']:.3f}--{g.loc[m, 'ci_high']:.3f})"
        body += (f"{ARCH_LABEL[a]} & {f('sens_05')} & {f('sens_tri')} & {g.loc['mean_prob', 'mean']:.3f} & {g.loc['sens_05_FST I-III', 'mean']:.3f} & {g.loc['sens_05_FST IV-VI', 'mean']:.3f}" + NL)
    n = int(e.query("metric=='sens_05'").n_images.iloc[0]); n1 = int(e.query("metric=='sens_05_FST I-III'").n_images.iloc[0]); n2 = int(e.query("metric=='sens_05_FST IV-VI'").n_images.iloc[0])
    w("tableS5_external.tex", body + tail(f"Fitzpatrick17k psoriasis images (n = {n}; FST I--III n = {n1}, IV--VI n = {n2}); averaged over the 10 fold-seed models; "
                                          "95\\% image-level bootstrap CI (1,000 resamples); mean $p$, mean predicted psoriasis probability. Eczema (2 images) could not be analysed, so specificity is not estimable externally."))


def s6():
    w("tableS6_hparams.tex", r"""\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lp{11.5cm}@{}}
\toprule
Setting & Value \\
\midrule
Input & $224\times224$ RGB, centre square crop, bicubic; ImageNet normalisation \\
Backbones & torchvision ImageNet weights: EfficientNet-B0 (V1), MobileNetV3-Large (V2), ResNet-50 (V2), VGG-16 (V1); last layer replaced by a 2-way layer \\
Optimiser & AdamW; lr $10^{-4}$ (pretrained layers), $10^{-3}$ (new layer); weight decay $10^{-4}$; batch 32; bfloat16 autocast \\
Loss & class-weighted cross-entropy, weights $n/(2n_c)$ from the fold's training images \\
Schedule & $\le$25 epochs; early stopping on inner-validation case-level AUROC (patience 6); best checkpoint \\
Augmentation & random resized crop (scale 0.7--1), horizontal/vertical flips, $90^\circ$ rotations \\
Calibration & temperature scaling on validation image logits, $T\in[0.25,10]$ (200 log-spaced values) \\
Triage threshold & per fold, highest threshold with $\ge$0.90 validation sensitivity \\
ONNX export & opset 17 (TorchScript exporter), dynamic batch \\
INT8 & ONNX Runtime 1.30 static QDQ, per-channel INT8 weights, UINT8 activations, 64 calibration images from the fold's training cases; Percentile (99.999) and dynamic variants \\
Benchmark & batch 1; 10 warm-up and 100 timed runs on 100 different test images; fresh process per configuration; 3 repetitions in random order \\
\bottomrule
\end{tabular*}
""")


if __name__ == "__main__":
    fns = dict(t2=t2, t3=t3, t4=t4, s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, s6=s6)
    for k in sys.argv[1:] or list(fns):
        fns[k](); print("ok", k)
