"""Export the seed-0 network of every fold and architecture to ONNX (fp32) and to a statically quantised INT8 ONNX
model, then run both on the fold's test images on the CPU with ONNX Runtime.

INT8 variants (ONNX Runtime post-training quantisation; calibration on 64 images from the fold's training cases,
seed 0; test images are never used for calibration):
  int8     static, QDQ, per-channel symmetric INT8 weights, unsigned 8-bit activations, MinMax calibration
           (pre-specified primary variant)
  int8pct  as int8 with Percentile (99.999) calibration      } added after a smoke test on training images showed
  int8dyn  dynamic quantisation (INT8 weights, activations   } that the primary variant degraded EfficientNet-B0
           quantised at run time; no calibration)            } (secondary, disclosed as such)
Outputs: 04_EXPERIMENTS/MODELS/onnx/{arch}_fold{k}_{fp32,int8}.onnx
         05_RESULTS/RAW_RESULTS/fold{k}/{arch}__seed0_ort.npz  (L_test_fp32, L_test_int8, L_test_int8pct, L_test_int8dyn)
         05_RESULTS/STATISTICS/model_complexity.csv            (parameters, MACs, file sizes)
"""
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
from common import ARCHS, DERIVED, MODELS_DIR, N_FOLDS, RAW_RESULTS, STATS
from models import build

ONNX_DIR = os.path.join(MODELS_DIR, "onnx"); os.makedirs(ONNX_DIR, exist_ok=True)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1); STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def prep(xb):
    return ((xb.transpose(0, 3, 1, 2).astype(np.float32) / 255) - MEAN) / STD


class Reader(CalibrationDataReader):
    def __init__(self, X):
        self.it = iter([prep(X[i:i + 1]) for i in range(len(X))])

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"input": x}


def macs(model):
    """Multiply-accumulate operations of Conv2d and Linear layers for one 224 x 224 image."""
    tot = [0]

    def hook(m, i, o):
        if isinstance(m, torch.nn.Conv2d):
            tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, torch.nn.Linear):
            tot[0] += o.numel() * m.in_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224))
    for h in hs:
        h.remove()
    return tot[0]


def run(path, X, threads=8, bs=16):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"input": prep(X[i:i + bs])})[0] for i in range(0, len(X), bs)])


def main():
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); X, cid = D["X"], D["case_id"]
    folds = pd.read_csv(os.path.join(DERIVED, "folds.csv"))
    rows = []
    for arch in ARCHS:
        for k in range(N_FOLDS):
            wpath = os.path.join(MODELS_DIR, f"{arch}_fold{k}_seed0.pt")
            out = os.path.join(RAW_RESULTS, f"fold{k}", f"{arch}__seed0_ort.npz")
            if not os.path.exists(wpath) or os.path.exists(out):
                continue
            m = build(arch, 2, pretrained=False); m.load_state_dict(torch.load(wpath, map_location="cpu")); m.eval()
            f32 = os.path.join(ONNX_DIR, f"{arch}_fold{k}_fp32.onnx"); i8 = os.path.join(ONNX_DIR, f"{arch}_fold{k}_int8.onnx")
            pre = f32.replace(".onnx", "_pre.onnx")
            torch.onnx.export(m, torch.zeros(1, 3, 224, 224), f32, input_names=["input"], output_names=["logits"],
                              dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
            quant_pre_process(f32, pre)
            role = pd.Series(cid).map(folds[folds.fold == k].set_index("case_id").role).values
            tr = np.where(role == "train")[0]; te = np.where(role == "test")[0]
            calib = np.random.default_rng(0).choice(tr, 64, replace=False)
            for path, meth in [(i8, CalibrationMethod.MinMax), (i8.replace("int8", "int8pct"), CalibrationMethod.Percentile)]:
                quantize_static(pre, path, Reader(X[calib]), quant_format=QuantFormat.QDQ, per_channel=True,
                                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=meth)
            quantize_dynamic(pre, i8.replace("int8", "int8dyn"), weight_type=QuantType.QUInt8)
            os.remove(pre)
            R = np.load(os.path.join(RAW_RESULTS, f"fold{k}", f"{arch}__seed0.npz"))
            assert (R["idx_test"] == te).all()
            np.savez_compressed(out, idx_test=te, L_test_fp32=run(f32, X[te]), L_test_int8=run(i8, X[te]),
                                L_test_int8pct=run(i8.replace("int8", "int8pct"), X[te]), L_test_int8dyn=run(i8.replace("int8", "int8dyn"), X[te]))
            print(arch, k, "exported and evaluated", flush=True)
    for arch in ARCHS:   # complexity of the fold-0 models (all architectures, recomputed on every call)
        wpath = os.path.join(MODELS_DIR, f"{arch}_fold0_seed0.pt"); f32 = os.path.join(ONNX_DIR, f"{arch}_fold0_fp32.onnx")
        if not os.path.exists(f32):
            continue
        m = build(arch, 2, pretrained=False); m.load_state_dict(torch.load(wpath, map_location="cpu")); m.eval()
        rows.append(dict(arch=arch, params_M=sum(p.numel() for p in m.parameters()) / 1e6, gmacs=macs(m) / 1e9,
                         pt_MB=os.path.getsize(wpath) / 2**20, onnx_fp32_MB=os.path.getsize(f32) / 2**20,
                         onnx_int8_MB=os.path.getsize(f32.replace("fp32", "int8")) / 2**20,
                         onnx_int8dyn_MB=os.path.getsize(f32.replace("fp32", "int8dyn")) / 2**20))
    pd.DataFrame(rows).to_csv(os.path.join(STATS, "model_complexity.csv"), index=False)


if __name__ == "__main__":
    main()
