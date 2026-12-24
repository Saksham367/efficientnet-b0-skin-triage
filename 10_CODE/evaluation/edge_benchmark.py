"""CPU deployment benchmark (Intel Core Ultra 9 185H laptop CPU, Windows 11; the power source is recorded with each result): single-image (batch 1)
latency and peak process memory for every architecture and runtime.

Runtimes: PyTorch eager fp32; ONNX Runtime fp32; ONNX Runtime INT8 static QDQ (int8) and dynamic (int8dyn); see
edge_export.py. Fold-0 models.
Threads: 1 (a proxy for a single low-power core) and 4.
Each configuration runs in a fresh subprocess: load the model, 10 warm-up runs, then 100 timed runs on 100 different
test images (preprocessing excluded); peak working set of the process (psutil peak_wset) after the timed runs, and
the working set before the model was loaded. Configurations are run in random order (seed 0), three repetitions.
Usage: python edge_benchmark.py            (driver; writes 05_RESULTS/STATISTICS/latency.csv)
       python edge_benchmark.py --one ARCH RUNTIME THREADS
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
from common import ARCHS, DERIVED, MODELS_DIR, STATS

RUNTIMES = ["torch_fp32", "ort_fp32", "ort_int8", "ort_int8dyn"]; THREADS = [1, 4]; REPS = 3
BENCH = os.path.join(DERIVED, "bench100.npy")


def one(arch, runtime, threads):
    import psutil
    import pandas as pd
    proc = psutil.Process()
    B = np.load(BENCH)   # 100 fold-0 test images, uint8 (small file so that data loading does not inflate the peak)
    mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1); std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
    xs = [((B[i:i + 1].transpose(0, 3, 1, 2).astype(np.float32) / 255) - mean) / std for i in range(len(B))]
    base = proc.memory_info().rss
    if runtime == "torch_fp32":
        import torch
        from models import build
        torch.set_num_threads(threads)
        m = build(arch, 2, pretrained=False); m.load_state_dict(torch.load(os.path.join(MODELS_DIR, f"{arch}_fold0_seed0.pt"), map_location="cpu")); m.eval()

        def f(x):
            with torch.inference_mode():
                return m(torch.from_numpy(x)).numpy()
    else:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        s = ort.InferenceSession(os.path.join(MODELS_DIR, "onnx", f"{arch}_fold0_{runtime[4:]}.onnx"), so, providers=["CPUExecutionProvider"])

        def f(x):
            return s.run(None, {"input": x})[0]
    for i in range(10):
        f(xs[i])
    t = []
    for x in xs:
        t0 = time.perf_counter(); f(x); t.append((time.perf_counter() - t0) * 1000)
    mi = proc.memory_info()
    print(json.dumps(dict(arch=arch, runtime=runtime, threads=threads, median_ms=float(np.median(t)), q1_ms=float(np.percentile(t, 25)),
                          q3_ms=float(np.percentile(t, 75)), p95_ms=float(np.percentile(t, 95)),
                          peak_MB=getattr(mi, "peak_wset", mi.rss) / 2**20, base_MB=base / 2**20)))


def wait_for_idle_cpu():
    """CPU latency is measured only when no other long CPU job of the workspace is running (lock file)."""
    import time as _t
    import glob as _g
    tools = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "_TOOLS")
    while _g.glob(os.path.join(tools, "CPU_BUSY*.lock")):
        _t.sleep(60)


def main():
    import pandas as pd
    wait_for_idle_cpu()
    D = np.load(os.path.join(DERIVED, "dataset224.npz")); folds = pd.read_csv(os.path.join(DERIVED, "folds.csv"))
    te = set(folds[(folds.fold == 0) & (folds.role == "test")].case_id)
    np.save(BENCH, D["X"][[i for i, c in enumerate(D["case_id"]) if c in te][:100]])
    cfg = [(a, r, t, rep) for a in ARCHS for r in RUNTIMES for t in THREADS for rep in range(REPS)]
    order = np.random.default_rng(0).permutation(len(cfg)); rows = []
    for j in order:
        a, r, t, rep = cfg[j]
        out = subprocess.run([sys.executable, __file__, "--one", a, r, str(t)], capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not line:
            print("FAILED", a, r, t, out.stderr[-500:], flush=True); continue
        d = json.loads(line[-1]); d["rep"] = rep
        try:
            import psutil
            bat = psutil.sensors_battery(); d["power_plugged"] = None if bat is None else bool(bat.power_plugged)
        except Exception:
            d["power_plugged"] = None
        rows.append(d); print(d, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(STATS, "latency.csv"), index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
