"""Extended error, agreement, quantisation-flip, variability and code analyses for the final manuscript of Paper 05
(no re-training; reads the stored out-of-fold logits).

  * per-case error at the triage operating point (fraction of the two seeds misclassified) by class, Fitzpatrick
    skin-type group and number of photographs, with 95% case-bootstrap CIs (B = 2000, seed 2026)
  * psoriasis cases missed by every architecture at the triage threshold in both seeds; false-positive overlap
  * agreement between architectures: Spearman correlation of case probabilities, Cohen kappa at the triage threshold
  * INT8 (static MinMax) prediction flips of the seed-0 ONNX models: direction by class, signed probability shift
  * per-fold, per-seed AUROC; best epoch and training time from the run metadata
  * code size (non-blank, non-comment Python lines per module)
Outputs: 05_RESULTS/STATISTICS/extended/*, 06_FIGURES/ERROR_ANALYSIS/figE1_error_analysis.*, 07_TABLES/FINAL/tableE_*.tex
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "evaluation")); sys.path.insert(0, os.path.join(HERE, "figure_generation"))
from common import ARCH_LABEL, ARCHS, DERIVED, FIGURES, N_FOLDS, PAPER_DIR, RAW_RESULTS, STATS  # noqa: E402
from evaluate import case_mean, load_all, softmax1  # noqa: E402
import pubstyle  # noqa: E402

OUT = os.path.join(STATS, "extended"); os.makedirs(OUT, exist_ok=True)
TAB = os.path.join(PAPER_DIR, "07_TABLES", "FINAL")
rng = np.random.default_rng(2026)
SHORT = {"effb0": "EffNet-B0", "mnv3l": "MNv3-L", "r50": "ResNet-50", "vgg16": "VGG-16"}


def boot_mean(v, B=2000):
    v = np.asarray(v, float); idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1); return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def code_loc(code_dir):
    loc = []
    for f in sorted(glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True)):
        n, in_doc = 0, False
        for line in open(f, encoding="utf-8"):
            s = line.strip(); q = s.count('"""') + s.count("'''")
            if q:
                if q % 2:
                    in_doc = not in_doc
                if s.startswith(('"""', "'''")) or in_doc or q % 2:
                    continue
            if in_doc or not s or s.startswith("#"):
                continue
            n += 1
        loc.append(dict(module=os.path.relpath(f, code_dir).replace("\\", "/"), lines=n))
    return pd.DataFrame(loc)


def main():
    P, cases, yE, fstE = load_all()
    fst = cases.fst.astype(str)
    cases["fst_group"] = np.where(fst.isin(["FST1", "FST2", "FST3"]), "FST I-III", np.where(fst.isin(["FST4", "FST5", "FST6"]), "FST IV-VI", "unknown"))
    cases["n_img"] = np.where(cases.n_images >= 3, "3 photos", np.where(cases.n_images == 2, "2 photos", "1 photo"))
    ids = P[("effb0", 0)]["test"]["clean"].index
    y = cases.loc[ids].label.values

    # per-case errors at the triage threshold
    W, PR = {}, {}
    for a in ARCHS:
        wr = []; pr = []
        for s in (0, 1):
            d = P[(a, s)]["test"]["clean"].loc[ids]
            wr.append(((d.p >= d.t_tri).astype(int).values != y).astype(int)); pr.append(d.p.values)
        W[a] = np.array(wr); PR[a] = np.mean(pr, 0)
    E = pd.DataFrame({a: W[a].mean(0) for a in ARCHS}, index=ids).join(cases[["label", "fst_group", "n_img"]])
    rows = []
    for a in ARCHS:
        for col, levels in (("label", [0, 1]), ("fst_group", ["FST I-III", "FST IV-VI"]), ("n_img", ["1 photo", "2 photos", "3 photos"])):
            for lv in levels:
                v = E.loc[E[col] == lv, a].values; mu, lo, hi = boot_mean(v)
                rows.append(dict(arch=a, factor=col, level={0: "Eczema", 1: "Psoriasis"}.get(lv, lv) if col == "label" else lv,
                                 n=len(v), err=mu, lo=lo, hi=hi))
        for (col, lv), name in ((("label", 1), "Psoriasis FST IV-VI"),):
            v = E.loc[(E.label == 1) & (E.fst_group == "FST IV-VI"), a].values; mu, lo, hi = boot_mean(v)
            rows.append(dict(arch=a, factor="pso_fst", level=name, n=len(v), err=mu, lo=lo, hi=hi))
        mu, lo, hi = boot_mean(E[a].values); rows.append(dict(arch=a, factor="all", level="All", n=len(E), err=mu, lo=lo, hi=hi))
    sub = pd.DataFrame(rows); sub.to_csv(os.path.join(OUT, "error_subgroups.csv"), index=False)

    pso = E.label == 1; ecz = E.label == 0
    missed_all = pso & np.logical_and.reduce([E[a] == 1 for a in ARCHS])
    fp_all = ecz & np.logical_and.reduce([E[a] == 1 for a in ARCHS])
    caught_all = pso & np.logical_and.reduce([E[a] == 0 for a in ARCHS])
    persist = dict(pso_missed_by_all=int(missed_all.sum()), pso_caught_by_all=int(caught_all.sum()), n_pso=int(pso.sum()),
                   ecz_fp_by_all=int(fp_all.sum()), n_ecz=int(ecz.sum()),
                   missed_all_single_photo=float((E[missed_all].n_img == "1 photo").mean()),
                   pso_single_photo=float((E[pso].n_img == "1 photo").mean()),
                   missed_all_fst=E[missed_all].fst_group.value_counts().to_dict(),
                   fp_all_fst=E[fp_all].fst_group.value_counts().to_dict(), ecz_fst=E[ecz].fst_group.value_counts().to_dict())
    # agreement
    agr = []
    for i, a in enumerate(ARCHS):
        for b in ARCHS[i + 1:]:
            pa = P[(a, 0)]["test"]["clean"].loc[ids]; pb = P[(b, 0)]["test"]["clean"].loc[ids]
            agr.append(dict(a=a, b=b, spearman=float(spearmanr(PR[a], PR[b])[0]),
                            kappa_triage=float(cohen_kappa_score((pa.p >= pa.t_tri).astype(int), (pb.p >= pb.t_tri).astype(int)))))
    agr = pd.DataFrame(agr); agr.to_csv(os.path.join(OUT, "agreement.csv"), index=False)
    ens = np.mean([PR[a] for a in ARCHS], 0)
    persist["ensemble_auroc_posthoc"] = float(roc_auc_score(y, ens))

    # INT8 flips (seed-0, MinMax static)
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); cid = D["case_id"]; yi = D["y"]
    flips = []
    for a in ARCHS:
        dp_by = {0: [], 1: []}; f32p, i8p, cids = [], [], []
        for k in range(N_FOLDS):
            R = np.load(os.path.join(RAW_RESULTS, f"fold{k}", f"{a}__seed0_ort.npz"))
            it = R["idx_test"]; p32 = softmax1(R["L_test_fp32"]); p8 = softmax1(R["L_test_int8"])
            f32p.append(case_mean(p32, cid[it])); i8p.append(case_mean(p8, cid[it]))
        f32p = pd.concat(f32p); i8p = pd.concat(i8p); lab = cases.loc[f32p.index].label.values
        d = (i8p - f32p).values
        flips.append(dict(arch=a, dp_pso=float(d[lab == 1].mean()), dp_ecz=float(d[lab == 0].mean()),
                          absdp=float(np.abs(d).mean()),
                          flip_pso_to_ecz=int(((f32p >= 0.5) & (i8p < 0.5)).sum()), flip_ecz_to_pso=int(((f32p < 0.5) & (i8p >= 0.5)).sum()),
                          auroc_fp32=float(roc_auc_score(lab, f32p)), auroc_int8=float(roc_auc_score(lab, i8p)),
                          sd_prob_fp32=float(f32p.std()), sd_prob_int8=float(i8p.std())))
    flips = pd.DataFrame(flips); flips.to_csv(os.path.join(OUT, "int8_flips.csv"), index=False)

    # per fold-seed AUROC, run metadata
    fs = []
    for a in ARCHS:
        for s in (0, 1):
            d = P[(a, s)]["test"]["clean"]
            for k in range(N_FOLDS):
                dk = d[d.fold == k]; fs.append(dict(arch=a, seed=s, fold=k, auroc=roc_auc_score(cases.loc[dk.index].label, dk.p)))
    fs = pd.DataFrame(fs); fs.to_csv(os.path.join(OUT, "fold_seed_auroc.csv"), index=False)
    meta = pd.DataFrame([dict(arch=j["arch"], fold=j["fold"], seed=j["seed"], epoch=j["best_epoch"], minutes=j["train_seconds"] / 60, val=j["val_auc"])
                         for j in (json.load(open(f)) for f in glob.glob(os.path.join(RAW_RESULTS, "fold*", "*_meta.json")))])
    pooled = {(a, s): roc_auc_score(cases.loc[P[(a, s)]["test"]["clean"].index].label, P[(a, s)]["test"]["clean"].p) for a in ARCHS for s in (0, 1)}
    var = pd.DataFrame([dict(arch=a, fold_min=fs[fs.arch == a].auroc.min(), fold_max=fs[fs.arch == a].auroc.max(), fold_sd=fs[fs.arch == a].auroc.std(ddof=1),
                             seed0=pooled[(a, 0)], seed1=pooled[(a, 1)], ep_min=meta[meta.arch == a].epoch.min(), ep_max=meta[meta.arch == a].epoch.max(),
                             minutes=meta[meta.arch == a].minutes.mean(), total_min=meta[meta.arch == a].minutes.sum(), val=meta[meta.arch == a].val.mean())
                        for a in ARCHS]).set_index("arch")
    var.to_csv(os.path.join(OUT, "variability.csv"))
    loc = code_loc(HERE); loc.to_csv(os.path.join(OUT, "code_loc.csv"), index=False)

    summary = dict(persistent=persist, agreement=agr.round(3).to_dict(orient="records"), int8=flips.round(4).to_dict(orient="records"),
                   variability=var.round(3).to_dict(orient="index"), code=dict(modules=len(loc), lines=int(loc.lines.sum())))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str)); print(sub.round(3).to_string())

    # ---------------- figure ----------------
    pubstyle.apply(); import matplotlib.pyplot as plt
    cols = {a: pubstyle.SERIES[i] for i, a in enumerate(ARCHS)}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.5, 1.0, 1.0]))
    ax = axes[0]; lv = ["Eczema", "Psoriasis", "FST I-III", "FST IV-VI", "1 photo", "2 photos", "3 photos"]
    x = np.arange(len(lv)); w = 0.18
    for i, a in enumerate(ARCHS):
        d = sub[(sub.arch == a) & sub.factor.isin(["label", "fst_group", "n_img"])].set_index("level").loc[lv]
        ax.errorbar(x + (i - 1.5) * w, d.err, yerr=[d.err - d.lo, d.hi - d.err], fmt="o", ms=3, lw=0.8, color=cols[a], label=ARCH_LABEL[a])
    ax.set_xticks(x); ax.set_xticklabels(lv, rotation=35, ha="right"); ax.set_ylim(0, 0.6); ax.set_ylabel("Per-case error rate (triage)")
    ax.set_title("(a) errors at the triage threshold", loc="left"); ax.legend(fontsize=6.3, loc="upper left", ncol=2)
    ax = axes[1]
    M = np.eye(4)
    for _, r in agr.iterrows():
        i, j = ARCHS.index(r.a), ARCHS.index(r.b); M[i, j] = M[j, i] = r.spearman
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.6 else pubstyle.INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels([SHORT[a] for a in ARCHS], rotation=35, ha="right")
    ax.set_yticklabels([SHORT[a] for a in ARCHS]); ax.set_title("(b) Spearman of case probs", loc="left")
    ax = axes[2]
    for i, a in enumerate(ARCHS):
        v = fs[fs.arch == a]
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), v.auroc, s=9, color=cols[a], alpha=0.85)
        ax.hlines(v.auroc.mean(), i - 0.25, i + 0.25, color=pubstyle.INK, lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[a] for a in ARCHS], rotation=35, ha="right")
    ax.set_ylabel("AUROC per fold and seed"); ax.set_title("(c) fold/seed variability", loc="left")
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "ERROR_ANALYSIS"), "figE1_error_analysis")

    # ---------------- tables ----------------
    lv = ["All", "Eczema", "Psoriasis", "FST I-III", "FST IV-VI", "Psoriasis FST IV-VI", "1 photo", "2 photos", "3 photos"]
    L = [r"\begin{tabular}{@{}lr" + "c" * 4 + r"@{}}", r"\toprule", "Subgroup & $n$ & " + " & ".join(ARCH_LABEL[a] for a in ARCHS) + r" \\", r"\midrule"]
    for l in lv:
        d = sub[sub.level == l].set_index("arch")
        L.append(l.replace("-", "--") + f" & {int(d.n.iloc[0])} & " + " & ".join(f"{d.loc[a, 'err']:.2f} ({d.loc[a, 'lo']:.2f}--{d.loc[a, 'hi']:.2f})" for a in ARCHS) + r" \\")
        if l in ("All", "Psoriasis", "Psoriasis FST IV-VI"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_error_subgroups.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r"Architecture & \multicolumn{2}{c}{AUROC per fold} & Fold SD & \multicolumn{2}{c}{Pooled AUROC} & Best epoch & Min/run \\",
         r" & min & max & & seed 0 & seed 1 & range & \\", r"\midrule"]
    for a in ARCHS:
        v = var.loc[a]
        L.append(f"{ARCH_LABEL[a]} & {v.fold_min:.3f} & {v.fold_max:.3f} & {v.fold_sd:.3f} & {v.seed0:.3f} & {v.seed1:.3f} & {int(v.ep_min)}--{int(v.ep_max)} & {v.minutes:.1f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_variability.tex"), "w").write("\n".join(L) + "\n")
    roles = {"common.py": "paths, classes, constants, device and seeding",
             "preprocessing/build_dataset.py": "cohort, near-duplicate groups, folds, external set",
             "preprocessing/perturb.py": "seven acquisition perturbations",
             "experiments/models.py": "the four architectures with a two-way head",
             "experiments/train.py": "training with one recipe; exports logits for all perturbations",
             "evaluation/evaluate.py": "metrics, operating points, calibration, contrasts, robustness, external",
             "evaluation/edge_export.py": "ONNX export and three INT8 variants",
             "evaluation/edge_benchmark.py": "CPU latency and memory benchmark",
             "evaluation/error_analysis_extended.py": "error, agreement, INT8-flip and variability analyses",
             "evaluation/explain_quant.py": "Grad-CAM and activation-range analysis",
             "figure_generation/make_figures.py": "result figures", "figure_generation/pubstyle.py": "figure style",
             "table_generation/make_tables.py": "LaTeX tables"}
    L = [r"\begin{tabular}{@{}p{5.4cm}p{6.4cm}r@{}}", r"\toprule", r"Module & Role & Lines \\", r"\midrule"]
    for _, r in loc.iterrows():
        L.append(r"\texttt{" + r["module"].replace("_", r"\_").replace("/", r"/\allowbreak{}") + "} & " + roles.get(r["module"], "") + f" & {r['lines']}" + r" \\")
    L += [r"\midrule", f"Total ({len(loc)} modules) & & {int(loc.lines.sum())}" + r" \\", r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tableE_code.tex"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
