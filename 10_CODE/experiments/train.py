"""Fine-tune one architecture for one outer fold and seed (eczema vs psoriasis) and export image-level probabilities
for the validation and test images (clean and perturbed) and for the external Fitzpatrick17k images.

Identical recipe for every architecture: ImageNet-pretrained backbone (lr 1e-4) and new 2-way layer (lr 1e-3),
AdamW (weight decay 1e-4), batch 32, class-weighted cross-entropy (weights n / (K n_c) from the fold's training
images), bfloat16 autocast, <= 25 epochs, early stopping on inner-validation case-level AUROC (patience 6), best
checkpoint. Augmentation (training only): random resized crop (scale 0.7-1), horizontal/vertical flips,
90-degree rotations.
Usage: python train.py --arch effb0 --fold 0 --seed 0 [--save_weights]
Output: 05_RESULTS/RAW_RESULTS/fold{k}/{arch}__seed{s}.npz and _meta.json; MODELS/{arch}_fold{k}_seed{s}.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "preprocessing"))
from common import ARCHS, CLASSES, DERIVED, MODELS_DIR, RAW_RESULTS, device, seed_everything
from models import build, head_params
from perturb import PERTURBATIONS, apply_all

K = len(CLASSES)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(xb, dev):
    x = torch.as_tensor(xb).permute(0, 3, 1, 2).float().div(255)
    return ((x - MEAN) / STD).to(dev)


def augment(x, g):
    out = []
    for i in range(len(x)):
        xi = x[i]
        s = g.uniform(0.7, 1.0); side = int(round(224 * np.sqrt(s)))
        a, b = g.integers(0, 224 - side + 1, 2)
        xi = F.interpolate(xi[None, :, a:a + side, b:b + side], size=224, mode="bilinear", align_corners=False)[0]
        if g.random() < 0.5: xi = xi.flip(-1)
        if g.random() < 0.5: xi = xi.flip(-2)
        xi = torch.rot90(xi, int(g.integers(4)), (1, 2))
        out.append(xi)
    return torch.stack(out)


@torch.no_grad()
def predict(model, X, dev, bs=64):
    model.eval(); L = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            o = model(to_input(X[i:i + bs], dev))
        L.append(o.float().cpu().numpy())
    return np.concatenate(L)   # logits


def case_auc(L, y_img, cases):
    p = torch.softmax(torch.tensor(L), 1)[:, 1].numpy()
    df = pd.DataFrame(dict(p=p, y=y_img, case=cases)).groupby("case").mean()
    return roc_auc_score(df.y.round().astype(int), df.p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--save_weights", action="store_true")
    a = ap.parse_args()
    seed_everything(1000 * a.fold + a.seed); g = np.random.default_rng(1000 * a.fold + a.seed); dev = device()
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); E = np.load(os.path.join(DERIVED, "external224.npz"))
    folds = pd.read_csv(os.path.join(DERIVED, "folds.csv"))
    role = pd.Series(D["case_id"]).map(folds[folds.fold == a.fold].set_index("case_id").role).values
    idx = {r: np.where(role == r)[0] for r in ["train", "val", "test"]}
    X, y, cid = D["X"], D["y"], D["case_id"]
    ytr = y[idx["train"]]; cnt = np.bincount(ytr, minlength=K)
    w = torch.tensor(len(ytr) / (K * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    model = build(a.arch, K).to(dev)
    new = {id(p) for p in head_params(a.arch, model)}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in new], "lr": 1e-4},
                             {"params": [p for p in model.parameters() if id(p) in new], "lr": 1e-3}], weight_decay=1e-4)
    best, best_state, wait, ep_best, t0, hist = -1, None, 0, 0, time.time(), []
    for ep in range(a.epochs):
        model.train(); perm = g.permutation(idx["train"]); tl = 0
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            if len(b) < 2:
                continue
            xb = augment(to_input(X[b], dev), g); yb = torch.as_tensor(y[b], device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb).float(), yb, weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(b)
        auc = case_auc(predict(model, X[idx["val"]], dev), y[idx["val"]], cid[idx["val"]])
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(perm), val_auc=auc, seconds=round(time.time() - t0, 1)))
        print(hist[-1], flush=True)
        if auc > best + 1e-4:
            best, wait, ep_best = auc, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    train_s = time.time() - t0
    out = dict(idx_val=idx["val"], idx_test=idx["test"])
    out["L_val"] = predict(model, X[idx["val"]], dev)
    for pert in PERTURBATIONS:
        Xt = X[idx["test"]] if pert == "clean" else apply_all(X[idx["test"]], pert)
        out[f"L_test_{pert}"] = predict(model, Xt, dev)
    out["L_ext"] = predict(model, E["X"], dev)
    od = os.path.join(RAW_RESULTS, f"fold{a.fold}"); os.makedirs(od, exist_ok=True)
    tag = f"{a.arch}__seed{a.seed}"
    np.savez_compressed(os.path.join(od, tag + ".npz"), **out)
    meta = dict(fold=a.fold, seed=a.seed, arch=a.arch, best_epoch=ep_best, val_auc=best, train_seconds=round(train_s, 1),
                params=sum(p.numel() for p in model.parameters()), n_train=len(idx["train"]), class_weights=w.tolist(),
                device=str(dev), history=hist)
    json.dump(meta, open(os.path.join(od, tag + "_meta.json"), "w"), indent=1)
    if a.save_weights:
        torch.save({k: v.float().cpu() for k, v in model.state_dict().items()}, os.path.join(MODELS_DIR, f"{a.arch}_fold{a.fold}_seed{a.seed}.pt"))
    print("done", tag, f"fold {a.fold}", f"best epoch {ep_best}", f"val AUROC {best:.3f}", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
