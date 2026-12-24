"""Build the eczema vs psoriasis image dataset and fold assignment for Paper 05.

Cohort: SCIN cases whose highest-weighted dermatologist condition is Eczema or Psoriasis and is not tied
(MIN_WEIGHT = 0: no minimum share). Every image of a case keeps the case label (psoriasis = 1).
Leakage groups: cases sharing a near-duplicate image (64-bit dHash, Hamming <= 4) are merged into one group.
Folds: StratifiedGroupKFold(5) over cases (seed 0); within each fold's training cases a group-disjoint inner
validation split of one fifth (seed 100 + fold) for early stopping, temperature scaling and threshold selection.
External set: Fitzpatrick17k eczema/psoriasis images that could be downloaded (never used for training).
Preprocessing: centre square crop, resize to 224 x 224 (bicubic), uint8 RGB.
Outputs: DERIVED_DATA/dataset224.npz, images.csv, cases.csv, folds.csv, external224.npz, audit.json
"""
import ast
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CLASSES, DERIVED, FITZ_MAP, FITZ_DIR, IMG, MIN_WEIGHT, N_FOLDS, SCIN_DIR


def top_label(s):
    d = ast.literal_eval(s) if isinstance(s, str) else {}
    if not d:
        return None, True, 0.0
    b = max(d, key=d.get); tot = sum(d.values())
    return b, sum(v == d[b] for v in d.values()) > 1, d[b] / tot if tot else 0.0


def load(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((IMG, IMG), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def dhash(path):
    g = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def main():
    c = pd.read_csv(os.path.join(SCIN_DIR, "scin_cases.csv")); l = pd.read_csv(os.path.join(SCIN_DIR, "scin_labels.csv"))
    l[["top", "tie", "w"]] = l.weighted_skin_condition_label.apply(lambda s: pd.Series(top_label(s)))
    m = c.merge(l, on="case_id")
    cand = m[m.top.isin(CLASSES) & ~m.tie]
    excluded_weight = int((cand.w < MIN_WEIGHT).sum())
    m = cand[cand.w >= MIN_WEIGHT]
    rows, missing = [], 0
    for _, r in m.iterrows():
        for k in (1, 2, 3):
            p = r[f"image_{k}_path"]
            if isinstance(p, str):
                f = os.path.join(SCIN_DIR, "images", os.path.basename(p).replace(".png", ".jpg"))
                if os.path.exists(f):
                    fst = r.dermatologist_fitzpatrick_skin_type_label_1
                    rows.append(dict(case_id=r.case_id, label=CLASSES.index(r.top), file=f, weight=r.w,
                                     fst=fst if isinstance(fst, str) else "UNKNOWN"))
                else:
                    missing += 1
    im = pd.DataFrame(rows)
    H = np.array([dhash(f) for f in im.file]); cid = im.case_id.values
    parent = {x: x for x in set(cid)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    pairs = 0
    for a in range(len(H)):
        d = (H[a + 1:] != H[a]).sum(-1)
        for b in np.where(d <= 4)[0] + a + 1:
            if cid[a] != cid[b]:
                parent[find(cid[a])] = find(cid[b]); pairs += 1
    cases = im.groupby("case_id").agg(label=("label", "first"), n_images=("file", "size"), fst=("fst", "first"),
                                      weight=("weight", "first")).reset_index()
    cases["group"] = cases.case_id.map(find)
    cases["fold"] = -1
    sgk = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0)
    for k, (_, te) in enumerate(sgk.split(cases, cases.label, cases.group)):
        cases.loc[cases.index[te], "fold"] = k
    folds = []
    for k in range(N_FOLDS):
        tr = cases[cases.fold != k]
        itr, iva = next(StratifiedGroupKFold(5, shuffle=True, random_state=100 + k).split(tr, tr.label, tr.group))
        for idx, role in [(itr, "train"), (iva, "val")]:
            folds += [dict(fold=k, case_id=cs, role=role) for cs in tr.case_id.values[idx]]
        folds += [dict(fold=k, case_id=cs, role="test") for cs in cases[cases.fold == k].case_id]
    folds = pd.DataFrame(folds)
    X = np.stack([load(f) for f in im.file])
    np.savez_compressed(os.path.join(DERIVED, "dataset224.npz"), X=X, y=im.label.values, case_id=im.case_id.values)
    im.to_csv(os.path.join(DERIVED, "images.csv"), index=False)
    cases.to_csv(os.path.join(DERIVED, "cases.csv"), index=False)
    folds.to_csv(os.path.join(DERIVED, "folds.csv"), index=False)
    f = pd.read_csv(os.path.join(FITZ_DIR, "fitzpatrick17k.csv"))
    have = {x[:-4] for x in os.listdir(os.path.join(FITZ_DIR, "images"))}
    f = f[f.md5hash.isin(have) & f.label.isin(list(FITZ_MAP))].reset_index(drop=True)
    XE = np.stack([load(os.path.join(FITZ_DIR, "images", h + ".jpg")) for h in f.md5hash])
    np.savez_compressed(os.path.join(DERIVED, "external224.npz"), X=XE, y=f.label.map(FITZ_MAP).values,
                        fst=f.fitzpatrick_scale.values, md5=f.md5hash.values)
    f.to_csv(os.path.join(DERIVED, "external.csv"), index=False)
    audit = dict(candidate_cases=int(len(cand)), excluded_low_weight=excluded_weight, cases=int(len(cases)),
                 images=int(len(im)), missing_images=missing,
                 cases_per_class={CLASSES[i]: int((cases.label == i).sum()) for i in range(len(CLASSES))},
                 images_per_class={CLASSES[i]: int((im.label == i).sum()) for i in range(len(CLASSES))},
                 near_duplicate_pairs=pairs, groups=int(cases.group.nunique()),
                 fold_sizes={int(k): {r: int(((folds.fold == k) & (folds.role == r)).sum()) for r in ["train", "val", "test"]} for k in range(N_FOLDS)},
                 case_fst=cases.fst.value_counts().to_dict(),
                 external_images=int(len(f)), external_per_class={CLASSES[i]: int((f.label.map(FITZ_MAP) == i).sum()) for i in range(len(CLASSES))},
                 external_fst=f.fitzpatrick_scale.value_counts().to_dict())
    json.dump(audit, open(os.path.join(DERIVED, "audit.json"), "w"), indent=1, default=int)
    print(json.dumps(audit, indent=1, default=int))


if __name__ == "__main__":
    main()
