"""Explainability and quantisation-mechanism analyses for Paper 05 (fold-0, seed-0 stored weights; CPU; post hoc).

1. Activation-range analysis. Forward hooks on every activation-function call (ReLU, ReLU6, SiLU, Hardswish) of
   each architecture, on the same 64 calibration images from the fold's training cases that were used for static
   INT8 quantisation (numpy default_rng(0)). Per activation site:
     outlier ratio  = max / 99.99th percentile of the activation values,
     channel spread = max over channels of the per-channel maximum / median over channels of the per-channel maximum,
     SQNR (dB)      = 10 log10( mean(x^2) / mean((x - Q(x))^2) ), Q = per-tensor unsigned 8-bit fake quantisation with
                      MinMax range [min, max] (the static MinMax activation scheme).
2. Grad-CAM of the psoriasis logit at the last convolutional stage (EfficientNet-B0 / MobileNetV3-Large: last
   feature block; ResNet-50: layer4; VGG-16: last ReLU before the final max pool, average-pooled to 7 x 7) for all
   fold-0 test images; pairwise Pearson correlation of the maps between architectures; example figure.
Outputs: 05_RESULTS/STATISTICS/extended/activation_ranges.csv, explain_summary.json;
         06_FIGURES/RESULTS/figE2_gradcam.*, figE3_activation_ranges.*
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments")); sys.path.insert(0, os.path.join(HERE, "figure_generation"))
from common import ARCH_LABEL, ARCHS, DERIVED, FIGURES, MODELS_DIR, STATS  # noqa: E402
from models import build  # noqa: E402
import pubstyle  # noqa: E402

OUT = os.path.join(STATS, "extended"); os.makedirs(OUT, exist_ok=True)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ACTS = (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Hardswish)
torch.set_num_threads(8)


def to_input(xb):
    return (torch.as_tensor(xb).permute(0, 3, 1, 2).float().div(255) - MEAN) / STD


def load(a):
    m = build(a, 2, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(MODELS_DIR, f"{a}_fold0_seed0.pt"), map_location="cpu")); return m.eval()


def fake_q_sqnr(x):
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.inf
    s = (hi - lo) / 255; q = torch.clamp(torch.round((x - lo) / s), 0, 255) * s + lo
    return float(10 * torch.log10((x ** 2).mean() / ((x - q) ** 2).mean().clamp_min(1e-20)))


def activation_ranges(a, X):
    m = load(a); recs = []

    def hook(mod, inp, out):
        o = out.detach().float()
        flat = o.flatten()
        sub = flat[torch.randperm(flat.numel())[:2_000_000]] if flat.numel() > 2_000_000 else flat
        p9999 = float(torch.quantile(sub, 0.9999))
        cmax = o.transpose(0, 1).reshape(o.shape[1], -1).amax(1)
        recs.append(dict(arch=a, site=len(recs), kind=type(mod).__name__, max=float(flat.max()), p9999=p9999,
                         outlier_ratio=float(flat.max()) / max(p9999, 1e-6),
                         channel_spread=float(cmax.max() / cmax.median().clamp_min(1e-6)) if o.dim() == 4 else np.nan,
                         sqnr_db=fake_q_sqnr(o)))
    hs = [mod.register_forward_hook(hook) for mod in m.modules() if isinstance(mod, ACTS)]
    with torch.no_grad():
        m(to_input(X))
    for h in hs:
        h.remove()
    return recs


def simulate_act_quant(a, Xcal, Xte, cid_te, y_te, gates):
    """Fake per-tensor UINT8 MinMax quantisation of every activation output (and, if gates, of every Sigmoid /
    Hardsigmoid gate output), ranges calibrated on Xcal; returns case-level AUROC fp32 vs simulated."""
    from sklearn.metrics import roc_auc_score
    m = load(a); kinds = ACTS + ((nn.Sigmoid, nn.Hardsigmoid) if gates else ())
    mods = [mod for mod in m.modules() if isinstance(mod, kinds)]
    rng_ = {}; mode = {"v": "cal"}; calls = {"i": 0}

    def hook(mod, inp, out):
        key = calls["i"]; calls["i"] += 1
        if mode["v"] == "cal":
            lo, hi = float(out.min()), float(out.max()); o = rng_.get(key, (lo, hi)); rng_[key] = (min(o[0], lo), max(o[1], hi)); return None
        if mode["v"] == "q":
            lo, hi = rng_[key]; sc = max(hi - lo, 1e-12) / 255
            return torch.clamp(torch.round((out - lo) / sc), 0, 255) * sc + lo
        return None
    hs = [mod.register_forward_hook(hook) for mod in mods]
    res = {}
    with torch.no_grad():
        for v in ("cal",):
            for i in range(len(Xcal)):
                calls["i"] = 0; m(to_input(Xcal[i:i + 1]))
        for v in ("fp", "q"):
            mode["v"] = v; P = []
            for i in range(0, len(Xte), 16):
                calls["i"] = 0
                if v == "q":
                    # per-call keys assume one forward per image batch; recompute keys per batch
                    pass
                P.append(torch.softmax(m(to_input(Xte[i:i + 16])), 1)[:, 1].numpy())
            p = pd.Series(np.concatenate(P)).groupby(cid_te).mean()
            res[v] = (p, float(roc_auc_score(pd.Series(y_te).groupby(cid_te).max().loc[p.index], p)))
    for h in hs:
        h.remove()
    return dict(auroc_fp32=res["fp"][1], auroc_sim=res["q"][1], mean_abs_dp=float((res["q"][0] - res["fp"][0]).abs().mean()),
                sites=len(rng_))


def target_layer(a, m):
    return {"effb0": lambda: m.features[-1], "mnv3l": lambda: m.features[-1], "r50": lambda: m.layer4,
            "vgg16": lambda: m.features[29]}[a]()


def gradcam(a, X, bs=16):
    m = load(a); store = {}
    tl = target_layer(a, m)
    h1 = tl.register_forward_hook(lambda mod, i, o: store.__setitem__("A", o))
    maps, probs = [], []
    for i in range(0, len(X), bs):
        x = to_input(X[i:i + bs]).requires_grad_(False)
        out = m(x); A = store["A"]
        g = torch.autograd.grad(out[:, 1].sum(), A)[0]
        cam = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        if cam.shape[-1] != 7:
            cam = F.adaptive_avg_pool2d(cam, 7)
        cam = cam[:, 0].detach(); cam = cam / cam.flatten(1).amax(1).clamp_min(1e-12).view(-1, 1, 1)
        maps.append(cam.numpy()); probs.append(torch.softmax(out.detach(), 1)[:, 1].numpy())
    h1.remove()
    return np.concatenate(maps), np.concatenate(probs)


def main():
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); X, y, cid = D["X"], D["y"], D["case_id"]
    folds = pd.read_csv(os.path.join(DERIVED, "folds.csv")); f0 = folds[folds.fold == 0].set_index("case_id").role
    role = pd.Series(cid).map(f0).values
    tr = np.where(role == "train")[0]; te = np.where(role == "test")[0]
    calib = np.random.default_rng(0).choice(tr, 64, replace=False)

    rpath = os.path.join(OUT, "activation_ranges.csv")
    if os.path.exists(rpath) and "--recompute" not in sys.argv:
        R = pd.read_csv(rpath)
    else:
        recs = []
        for a in ARCHS:
            recs += activation_ranges(a, X[calib]); print("ranges", a, flush=True)
        R = pd.DataFrame(recs); R.to_csv(rpath, index=False)
    act = {a: dict(sites=int((R.arch == a).sum()), outlier_median=float(R[R.arch == a].outlier_ratio.median()),
                   outlier_max=float(R[R.arch == a].outlier_ratio.max()),
                   spread_median=float(R[R.arch == a].channel_spread.median()),
                   sqnr_median=float(R[R.arch == a].sqnr_db.replace(np.inf, np.nan).median()),
                   sqnr_min=float(R[R.arch == a].sqnr_db.replace(np.inf, np.nan).min()),
                   frac_sqnr_lt_20=float((R[R.arch == a].sqnr_db < 20).mean()),
                   kinds=R[R.arch == a].kind.value_counts().to_dict()) for a in ARCHS}

    sim = {}
    for a in ARCHS:
        sim[a] = dict(acts=simulate_act_quant(a, X[calib], X[te], cid[te], y[te], False),
                      acts_gates=simulate_act_quant(a, X[calib], X[te], cid[te], y[te], True)); print("sim", a, sim[a], flush=True)
    cams, probs = {}, {}
    for a in ARCHS:
        cams[a], probs[a] = gradcam(a, X[te]); print("cam", a, flush=True)
    corr = {}
    for i, a in enumerate(ARCHS):
        for b in ARCHS[i + 1:]:
            r = [np.corrcoef(cams[a][j].ravel(), cams[b][j].ravel())[0, 1] for j in range(len(te))]
            corr[f"{a}-{b}"] = float(np.nanmean(r))
    centre = {a: float(cams[a][:, 2:5, 2:5].sum((1, 2)).mean() / cams[a].sum((1, 2)).mean()) for a in ARCHS}
    summary = dict(activation=act, simulated_activation_quant=sim, gradcam_corr=corr, gradcam_centre_share=centre, centre_uniform=9 / 49, n_test_images=int(len(te)))
    json.dump(summary, open(os.path.join(OUT, "explain_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))

    # example selection: psoriasis test images; 2 detected by all, 2 detected by VGG-16 but missed by EfficientNet-B0
    pos = np.where(y[te] == 1)[0]
    mn = np.min([probs[a][pos] for a in ARCHS], 0)
    allok = pos[np.argsort(-mn)[:2]]
    diff = probs["vgg16"][pos] - probs["effb0"][pos]
    cand = [p for p in pos[np.argsort(-diff)] if p not in allok][:2]
    sel = list(allok) + cand
    pubstyle.apply(); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(sel), 5, figsize=(7.2, 1.55 * len(sel)))
    for r, j in enumerate(sel):
        img = X[te][j]
        axes[r, 0].imshow(img); axes[r, 0].set_ylabel("all detect" if r < 2 else "EffNet misses", fontsize=7)
        for c, a in enumerate(ARCHS):
            cam = F.interpolate(torch.tensor(cams[a][j])[None, None], size=224, mode="bilinear", align_corners=False)[0, 0].numpy()
            axes[r, c + 1].imshow(img); axes[r, c + 1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r, c + 1].set_xlabel(f"p = {probs[a][j]:.2f}", fontsize=6.5, labelpad=1)
            if r == 0:
                axes[r, c + 1].set_title(ARCH_LABEL[a], fontsize=7.5)
        if r == 0:
            axes[r, 0].set_title("image", fontsize=7.5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "RESULTS"), "figE2_gradcam")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4))
    cols = {a: pubstyle.SERIES[i] for i, a in enumerate(ARCHS)}
    for i, a in enumerate(ARCHS):
        d = R[R.arch == a]
        axes[0].scatter(np.full(len(d), i) + np.random.default_rng(1).uniform(-0.2, 0.2, len(d)), d.outlier_ratio, s=5, color=cols[a], alpha=0.6)
        axes[1].scatter(np.full(len(d), i) + np.random.default_rng(1).uniform(-0.2, 0.2, len(d)), d.sqnr_db.replace(np.inf, np.nan), s=5, color=cols[a], alpha=0.6)
    axes[0].set_yscale("log"); axes[0].set_ylabel("max / 99.99th percentile"); axes[0].set_title("(a) activation outliers", loc="left")
    axes[1].set_ylabel("SQNR of 8-bit MinMax (dB)"); axes[1].set_title("(b) per-tensor quantisation SQNR", loc="left")
    axes[1].axhline(20, color=pubstyle.NEUTRAL, ls="--", lw=0.8)
    for ax in axes:
        ax.set_xticks(range(4)); ax.set_xticklabels([ARCH_LABEL[a] for a in ARCHS], rotation=20, ha="right")
    fig.tight_layout(); pubstyle.save(fig, os.path.join(FIGURES, "RESULTS"), "figE3_activation_ranges")


if __name__ == "__main__":
    main()
