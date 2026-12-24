"""Figures for Paper 05 (values read from 05_RESULTS).
fig1_workflow     study design (diagram)
fig2_frontier     accuracy-efficiency frontier: case-level AUROC (95% CI) vs CPU latency (1 thread, ONNX Runtime fp32) and model size
fig3_int8         AUROC of fp32 and the three INT8 variants per architecture (seed 0, pooled folds)
fig4_robustness   AUROC under acquisition perturbations
figS1_selective   balanced accuracy vs coverage (temperature-scaled, abstaining on least confident cases)
figS2_training    validation AUROC per epoch (all runs)
"""
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import pubstyle as ps
from common import ARCHS, ARCH_LABEL, FIGURES, RAW_RESULTS, STATS, VERIFIED

ps.apply()
COL = {a: ps.SERIES[i] for i, a in enumerate(ARCHS)}
MARK = {"effb0": "o", "mnv3l": "s", "r50": "^", "vgg16": "D"}
PERT = {"clean": "clean", "blur1": "blur r=1", "blur2": "blur r=2", "jpeg30": "JPEG q30", "jpeg10": "JPEG q10", "dark0.7": "dark ×0.7",
        "bright1.3": "bright ×1.3", "lowres112": "112 px"}


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    b = dict(fc="#eef4fc", ec=ps.SERIES[0]); o = dict(fc="#fdf0ea", ec=ps.SERIES[1]); g = dict(fc="#f3f3f1", ec=ps.INK2)
    d = ps.box(ax, 0.16, 0.76, 0.3, 0.36, "SCIN eczema vs psoriasis\n433 cases, 963 images\nnear-duplicate groups\n5 group-disjoint folds\n+ inner validation", fs=6.4, **b)
    t = ps.box(ax, 0.5, 0.76, 0.32, 0.36, "Same training recipe (GPU)\nEfficientNet-B0 | MobileNetV3-L\nResNet-50 | VGG-16\n2 seeds per fold", fs=6.4, **o)
    e = ps.box(ax, 0.84, 0.76, 0.3, 0.36, "External test\nFitzpatrick17k\n104 psoriasis images\n(sensitivity only)", fs=6.4, **b)
    a = ps.box(ax, 0.27, 0.2, 0.5, 0.26, "Accuracy: AUROC, sensitivity/specificity at 0.5 and at\nvalidation 90 %-sensitivity threshold; calibration and\ntemperature scaling; abstention; perturbations; skin type", fs=6.2, **g)
    c = ps.box(ax, 0.76, 0.2, 0.44, 0.26, "Deployment (laptop CPU, seed-0 models)\nONNX fp32 vs INT8 (static MinMax, Percentile,\ndynamic): accuracy, size, latency (1/4 threads),\npeak memory; PyTorch eager reference", fs=6.2, **g)
    ps.arrow(ax, d, t); ps.arrow(ax, t, e); ps.arrow(ax, t, a); ps.arrow(ax, t, c)
    ps.save(fig, os.path.join(FIGURES, "WORKFLOW"), "fig1_workflow")


def fig2():
    r = pd.read_csv(os.path.join(VERIFIED, "internal_metrics.csv")).query("metric == 'auroc'").set_index("arch")
    lat = pd.read_csv(os.path.join(STATS, "latency.csv")); cx = pd.read_csv(os.path.join(STATS, "model_complexity.csv")).set_index("arch")
    l1 = lat[(lat.runtime == "ort_fp32") & (lat.threads == 1)].groupby("arch").median_ms.median()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    for ax, xs, xl, ticks in [(axes[0], l1, "CPU latency per image, ms (ONNX Runtime fp32, 1 thread; log)", [3, 10, 30, 100, 300]),
                              (axes[1], cx.onnx_fp32_MB, "model size, MB (ONNX fp32; log)", [10, 30, 100, 300, 1000])]:
        for a in ARCHS:
            # EfficientNet-B0 and MobileNetV3-Large nearly coincide in size: nudge B0 and put its label on the left
            x = xs[a] * (0.93 if (a == "effb0" and ax is axes[1]) else 1.0)
            y = r.loc[a]; ax.errorbar(x, y["mean"], yerr=[[y["mean"] - y.ci_low], [y.ci_high - y["mean"]]], fmt=MARK[a], color=COL[a], ms=6, capsize=2, lw=1)
            off = (-8, -12) if a == "effb0" else (6, 4)
            ax.annotate(ARCH_LABEL[a], (x, y["mean"]), xytext=off, textcoords="offset points", fontsize=6.8, color=ps.INK, ha="right" if a == "effb0" else "left")
        ax.set_xscale("log"); ax.set_xlabel(xl, fontsize=7)
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(min(xs) / 2.5, max(xs) * 2.5)
    axes[0].set_ylabel("case-level AUROC (95% CI)")
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig2_frontier")


def fig3():
    q = pd.read_csv(os.path.join(VERIFIED, "int8.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 2.7)); x = np.arange(len(ARCHS)); w = 0.2
    lab = {"fp32": "ONNX fp32", "int8": "INT8 static MinMax (primary)", "int8pct": "INT8 static Percentile", "int8dyn": "INT8 dynamic"}
    for k, kind in enumerate(["fp32", "int8", "int8pct", "int8dyn"]):
        v = [q[(q.arch == a) & (q.variant == "int8")].auroc_ort_fp32.item() if kind == "fp32" else q[(q.arch == a) & (q.variant == kind)].auroc_int8.item() for a in ARCHS]
        ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=[ps.NEUTRAL, ps.SERIES[1], ps.SERIES[3], ps.SERIES[6]][k], label=lab[kind])
    ax.axhline(0.5, color=ps.INK2, lw=0.7, ls="--"); ax.text(len(ARCHS) - 0.5, 0.485, "chance", fontsize=6.5, color=ps.INK2, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([ARCH_LABEL[a] for a in ARCHS]); ax.set_ylabel("case-level AUROC (seed 0)"); ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=6.6, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig3_int8")


def fig4():
    rb = pd.read_csv(os.path.join(VERIFIED, "robustness.csv")); perts = list(PERT)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for a in ARCHS:
        v = [rb[(rb.arch == a) & (rb.pert == p)].auroc.item() for p in perts]
        ax.plot(range(len(perts)), v, "-", marker=MARK[a], ms=4, color=COL[a], label=ARCH_LABEL[a])
    ax.set_xticks(range(len(perts))); ax.set_xticklabels([PERT[p] for p in perts], fontsize=7); ax.set_ylabel("case-level AUROC")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "RESULTS"), "fig4_robustness")


def figS1():
    s = pd.read_csv(os.path.join(VERIFIED, "selective.csv"))
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for a in ARCHS:
        d = s[s.arch == a].sort_values("coverage", ascending=False)
        ax.plot(d.coverage, d.bacc, "-", marker=MARK[a], ms=4, color=COL[a], label=ARCH_LABEL[a])
    ax.invert_xaxis(); ax.set_xlabel("coverage (fraction of cases not referred)"); ax.set_ylabel("balanced accuracy of retained cases")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "SUPPLEMENTARY"), "figS1_selective")


def figS2():
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
    for ax, a in zip(axes, ARCHS):
        for f in sorted(glob.glob(os.path.join(RAW_RESULTS, "fold*", f"{a}__seed*_meta.json"))):
            h = json.load(open(f))["history"]
            ax.plot([x["epoch"] for x in h], [x["val_auc"] for x in h], lw=0.8, alpha=0.8, color=COL[a])
        ax.set_title(ARCH_LABEL[a], fontsize=7.5); ax.set_xlabel("epoch", fontsize=7)
    axes[0].set_ylabel("validation AUROC", fontsize=7)
    fig.tight_layout(); ps.save(fig, os.path.join(FIGURES, "SUPPLEMENTARY"), "figS2_training")


if __name__ == "__main__":
    fns = dict(fig1=fig1, fig2=fig2, fig3=fig3, fig4=fig4, figS1=figS1, figS2=figS2)
    for k in sys.argv[1:] or list(fns):
        fns[k](); print("ok", k)
