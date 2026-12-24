"""Evaluation for Paper 05 (eczema vs psoriasis; positive class = psoriasis; case probability = mean of the image
probabilities of the case).

Internal: for each architecture and seed, test predictions of the five outer folds are pooled (each case tested once).
  Threshold-free: AUROC (primary), AUPRC.
  Operating points: (a) 0.5 (class-weighted training); (b) per fold, the highest threshold that reaches >= 0.90
  sensitivity on that fold's inner-validation cases (triage operating point). Sensitivity, specificity, balanced
  accuracy at each.
  Calibration: Brier score and ECE (10 equal-width bins of the psoriasis probability), before and after temperature
  scaling (one temperature per fold-seed model fitted on validation image logits by minimising the negative log
  likelihood over T in [0.25, 10], log-spaced grid of 200).
  Point estimate = mean over seeds; 95% CI = case-level bootstrap (B = 2000, seed 2026), metric recomputed per seed.
Pre-specified comparisons (paired bootstrap on the same resamples, Holm within metric):
  EfficientNet-B0 minus each of MobileNetV3-Large, ResNet-50 and VGG-16 for AUROC and balanced accuracy (0.5).
  Non-inferiority of EfficientNet-B0 to ResNet-50 on AUROC with margin 0.05 (lower 95% bound of the difference > -0.05).
Selective prediction: cases ranked by |p - 0.5| after temperature scaling; balanced accuracy at coverage 1.0 ... 0.5.
Robustness: AUROC and balanced accuracy under each test-time perturbation.
Subgroups: AUROC and sensitivity by Fitzpatrick skin type (I-III, IV-VI).
External (Fitzpatrick17k psoriasis images, n = 104; eczema n = 2 is not analysed): sensitivity at both operating
  points and mean psoriasis probability, averaged over the 10 fold-seed models; image bootstrap (B = 1000).
INT8 (seed 0, ONNX Runtime): AUROC and balanced accuracy of the fp32 and INT8 ONNX models (static MinMax = primary;
  static Percentile and dynamic = secondary) on the pooled test cases, paired bootstrap difference (B = 1000) and
  agreement of the predicted class.
Outputs: VERIFIED_RESULTS/*.csv, STATISTICS/contrasts.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preprocessing"))
from common import ARCHS, DERIVED, N_FOLDS, RAW_RESULTS, STATS, VERIFIED
from perturb import PERTURBATIONS

SEEDS = [0, 1]; B = 2000; TGRID = np.exp(np.linspace(np.log(0.25), np.log(10), 200))


def softmax1(L, T=1.0):
    z = L / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e[:, 1] / e.sum(1)


def fit_T(L, y):
    nll = [-np.mean(np.log(np.clip(np.where(y == 1, softmax1(L, t), 1 - softmax1(L, t)), 1e-12, 1))) for t in TGRID]
    return float(TGRID[int(np.argmin(nll))])


def case_mean(p, cases):
    return pd.Series(p).groupby(cases, sort=False).mean()


def thr_sens(p, y, target=0.90):
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[k])


def binm(y, p, t):
    pr = p >= t; sens = (pr & (y == 1)).sum() / max((y == 1).sum(), 1); spec = (~pr & (y == 0)).sum() / max((y == 0).sum(), 1)
    return sens, spec, (sens + spec) / 2


def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(nb) if (b == i).any())


MET = ["auroc", "auprc", "sens_05", "spec_05", "bacc_05", "sens_tri", "spec_tri", "bacc_tri", "brier", "ece", "brier_ts", "ece_ts"]


def metrics(y, p, t_tri, pts):
    s5 = binm(y, p, 0.5); st = binm(y, p, t_tri)   # t_tri: per-case threshold of the case's fold
    return np.array([roc_auc_score(y, p), average_precision_score(y, p), *s5, *st, np.mean((p - y) ** 2), ece(y, p),
                     np.mean((pts - y) ** 2), ece(y, pts)])


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def load_all():
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); y_img, cid = D["y"], D["case_id"]
    cases = pd.read_csv(os.path.join(DERIVED, "cases.csv")).set_index("case_id")
    E = np.load(os.path.join(DERIVED, "external224.npz")); yE, fstE = E["y"], E["fst"]
    P = {}   # (arch, seed) -> dict
    for a in ARCHS:
        for s in SEEDS:
            rec = {pert: [] for pert in PERTURBATIONS}; ts = []; thr = []; ext = []; ext_t = []
            for k in range(N_FOLDS):
                R = np.load(os.path.join(RAW_RESULTS, f"fold{k}", f"{a}__seed{s}.npz"))
                iv, it = R["idx_val"], R["idx_test"]
                T = fit_T(R["L_val"], y_img[iv])
                pv = case_mean(softmax1(R["L_val"]), cid[iv]); t_tri = thr_sens(pv.values, cases.loc[pv.index].label.values)
                for pert in PERTURBATIONS:
                    pc = case_mean(softmax1(R[f"L_test_{pert}"]), cid[it]); pcts = case_mean(softmax1(R[f"L_test_{pert}"], T), cid[it])
                    rec[pert].append(pd.DataFrame(dict(case_id=pc.index, p=pc.values, p_ts=pcts.values, t_tri=t_tri, fold=k)))
                pe = softmax1(R["L_ext"]); ext.append(pe); ext_t.append(t_tri)
            P[(a, s)] = dict(test={pert: pd.concat(v).set_index("case_id").sort_index() for pert, v in rec.items()},
                             ext=np.array(ext), ext_t=np.array(ext_t))
    return P, cases, yE, fstE


def main():
    P, cases, yE, fstE = load_all()
    ids = P[(ARCHS[0], 0)]["test"]["clean"].index.values; y = cases.loc[ids].label.values; N = len(y)
    rng = np.random.default_rng(2026); boots = [rng.integers(0, N, N) for _ in range(B)]
    rows, bd = [], {}
    for a in ARCHS:
        d = [P[(a, s)]["test"]["clean"] for s in SEEDS]
        for x in d:
            assert (x.index.values == ids).all()
        pts = [metrics(y, x.p.values, x.t_tri.values, x.p_ts.values) for x in d]
        bm = np.array([np.mean([metrics(y[i], x.p.values[i], x.t_tri.values[i], x.p_ts.values[i]) for x in d], 0) for i in boots]); bd[a] = bm
        pt = np.mean(pts, 0); sd = np.std(pts, 0)
        for j, m in enumerate(MET):
            rows.append(dict(arch=a, metric=m, mean=pt[j], sd_seeds=sd[j], ci_low=np.percentile(bm[:, j], 2.5), ci_high=np.percentile(bm[:, j], 97.5),
                             n_cases=N, n_pos=int(y.sum())))
        print(a, dict(zip(MET, np.round(pt, 3))), flush=True)
    res = pd.DataFrame(rows); res.to_csv(os.path.join(VERIFIED, "internal_metrics.csv"), index=False)
    con = []
    for m in ["auroc", "bacc_05", "bacc_tri"]:
        j = MET.index(m); fam = []
        for ref in ["mnv3l", "r50", "vgg16"]:
            dd = bd["effb0"][:, j] - bd[ref][:, j]
            delta = res.query("arch=='effb0' and metric==@m")["mean"].item() - res.query("arch==@ref and metric==@m")["mean"].item()
            fam.append(dict(metric=m, arch="effb0", reference=ref, delta=delta, ci_low=np.percentile(dd, 2.5), ci_high=np.percentile(dd, 97.5),
                            ci90_low=np.percentile(dd, 5), p_raw=min(1.0, max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / B))))
        for f, adj in zip(fam, holm([f["p_raw"] for f in fam])):
            f["p_holm"] = adj
        con += fam
    con = pd.DataFrame(con); con["noninferior_margin_0.05"] = np.where(con.metric == "auroc", con.ci_low > -0.05, np.nan)
    con.to_csv(os.path.join(STATS, "contrasts.csv"), index=False)
    # selective prediction (temperature-scaled probabilities, threshold 0.5)
    sel = []
    for a in ARCHS:
        for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            v = []
            for s in SEEDS:
                x = P[(a, s)]["test"]["clean"]; conf = np.abs(x.p_ts.values - 0.5); n = int(round(cov * N))
                keep = np.argsort(-conf, kind="stable")[:n]
                v.append(binm(y[keep], x.p_ts.values[keep], 0.5) + (y[keep].mean(),))
            v = np.mean(v, 0)
            sel.append(dict(arch=a, coverage=cov, sens=v[0], spec=v[1], bacc=v[2], prevalence_retained=v[3]))
    pd.DataFrame(sel).to_csv(os.path.join(VERIFIED, "selective.csv"), index=False)
    # robustness
    rob = []
    for a in ARCHS:
        for pert in PERTURBATIONS:
            v = np.mean([[roc_auc_score(y, P[(a, s)]["test"][pert].p.values), binm(y, P[(a, s)]["test"][pert].p.values, 0.5)[2],
                          binm(y, P[(a, s)]["test"][pert].p.values, P[(a, s)]["test"][pert].t_tri.values)[0]] for s in SEEDS], 0)
            rob.append(dict(arch=a, pert=pert, auroc=v[0], bacc_05=v[1], sens_tri=v[2]))
    pd.DataFrame(rob).to_csv(os.path.join(VERIFIED, "robustness.csv"), index=False)
    # skin type
    fst = cases.loc[ids].fst.values
    grp = np.where(np.isin(fst, ["FST1", "FST2", "FST3"]), "FST I-III", np.where(np.isin(fst, ["FST4", "FST5", "FST6"]), "FST IV-VI", "unknown"))
    sub = []
    for a in ARCHS:
        for g in ["FST I-III", "FST IV-VI"]:
            mk = grp == g
            v = np.mean([[roc_auc_score(y[mk], P[(a, s)]["test"]["clean"].p.values[mk]), *binm(y[mk], P[(a, s)]["test"]["clean"].p.values[mk], 0.5)]
                         for s in SEEDS], 0)
            sub.append(dict(arch=a, group=g, n_cases=int(mk.sum()), n_pos=int(y[mk].sum()), auroc=v[0], sens_05=v[1], spec_05=v[2], bacc_05=v[3]))
    pd.DataFrame(sub).to_csv(os.path.join(VERIFIED, "subgroup_fst.csv"), index=False)
    # external psoriasis images
    pos = yE == 1; NE = int(pos.sum()); eb = [rng.integers(0, NE, NE) for _ in range(1000)]; ext = []
    for a in ARCHS:
        pe = np.concatenate([P[(a, s)]["ext"] for s in SEEDS])[:, pos]; te = np.concatenate([P[(a, s)]["ext_t"] for s in SEEDS])
        f = lambda i: np.array([(pe[:, i] >= 0.5).mean(), (pe[:, i] >= te[:, None]).mean(), pe[:, i].mean()])
        pt = f(np.arange(NE)); bm = np.array([f(i) for i in eb])
        for j, m in enumerate(["sens_05", "sens_tri", "mean_prob"]):
            ext.append(dict(arch=a, metric=m, mean=pt[j], ci_low=np.percentile(bm[:, j], 2.5), ci_high=np.percentile(bm[:, j], 97.5), n_images=NE))
        fe = fstE[pos]
        for g, mk in [("FST I-III", np.isin(fe, [1, 2, 3])), ("FST IV-VI", np.isin(fe, [4, 5, 6]))]:
            ext.append(dict(arch=a, metric=f"sens_05_{g}", mean=(pe[:, mk] >= 0.5).mean(), ci_low=np.nan, ci_high=np.nan, n_images=int(mk.sum())))
    pd.DataFrame(ext).to_csv(os.path.join(VERIFIED, "external.csv"), index=False)
    # INT8 vs fp32 (ONNX Runtime, seed 0): int8 = static MinMax (primary); int8pct, int8dyn = secondary variants
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); cid = D["case_id"]; q = []
    for a in ARCHS:
        f = [os.path.join(RAW_RESULTS, f"fold{k}", f"{a}__seed0_ort.npz") for k in range(N_FOLDS)]
        if not all(os.path.exists(x) for x in f):
            continue
        pc = {}
        for kind in ["fp32", "int8", "int8pct", "int8dyn"]:
            pc[kind] = pd.concat([case_mean(softmax1(np.load(x)[f"L_test_{kind}"]), cid[np.load(x)["idx_test"]]) for x in f]).sort_index()
            assert (pc[kind].index.values == ids).all()
        for kind in ["int8", "int8pct", "int8dyn"]:
            d = np.array([roc_auc_score(y[i], pc[kind].values[i]) - roc_auc_score(y[i], pc["fp32"].values[i]) for i in boots[:1000]])
            q.append(dict(arch=a, variant=kind, auroc_torch_bf16=roc_auc_score(y, P[(a, 0)]["test"]["clean"].p.values),
                          auroc_ort_fp32=roc_auc_score(y, pc["fp32"].values), auroc_int8=roc_auc_score(y, pc[kind].values),
                          delta_auroc=roc_auc_score(y, pc[kind].values) - roc_auc_score(y, pc["fp32"].values),
                          delta_ci_low=np.percentile(d, 2.5), delta_ci_high=np.percentile(d, 97.5),
                          bacc_ort_fp32=binm(y, pc["fp32"].values, 0.5)[2], bacc_int8=binm(y, pc[kind].values, 0.5)[2],
                          sens_int8=binm(y, pc[kind].values, 0.5)[0], spec_int8=binm(y, pc[kind].values, 0.5)[1],
                          agreement=((pc["fp32"].values >= 0.5) == (pc[kind].values >= 0.5)).mean(),
                          mean_abs_prob_diff=np.abs(pc["fp32"].values - pc[kind].values).mean(),
                          max_abs_prob_diff=np.abs(pc["fp32"].values - pc[kind].values).max()))
    pd.DataFrame(q).to_csv(os.path.join(VERIFIED, "int8.csv"), index=False)
    print(con.round(3).to_string()); print(pd.DataFrame(q).round(3).to_string())


if __name__ == "__main__":
    main()
