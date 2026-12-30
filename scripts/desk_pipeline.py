"""Isolated CPU inference benchmarks, including generation, repricing and execution."""

import json
import math
import platform
import resource
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import torch

from dhlab.desk.inference import ROOT, load_general
from dhlab.desk.market import _native, numpy_paths
from dhlab.desk.study import MODELS, dataset, evaluate, predictions


def reference(s, k, t, iv, side):
    w = iv * math.sqrt(t)
    d = np.log(s / k) / w + w / 2
    phi = np.exp(-0.5 * d**2) / math.sqrt(2 * math.pi)
    c = side * torch.special.ndtr(torch.from_numpy(side * d)).numpy()
    price = (
        s * c - side * k * torch.special.ndtr(torch.from_numpy(side * (d - w))).numpy()
    )
    return np.stack([price, c, phi / (s * w), s * phi * math.sqrt(t)], axis=-1)


def rates(a):
    return {str(p): float(np.percentile(a, p)) for p in (50, 95, 99)}


def matcher():
    book = _native.Book()
    times = []
    for i in range(21000):
        book.submit(False, 2, 10001, False)
        book.submit(False, 3, 10002, False)
        start = perf_counter_ns()
        _, left, fills = book.submit(True, 5)
        elapsed = perf_counter_ns() - start
        if left or len(fills) != 2:
            raise ValueError("fill parity")
        if i >= 1000:
            times.append(elapsed / 1000)
    start = perf_counter_ns()
    for _ in range(100000):
        book.submit(False, 2, 10001, False)
        book.submit(False, 3, 10002, False)
        book.submit(True, 5)
    return {
        "submitUs": rates(times),
        "messagesPerSecond": 300000 * 1e9 / (perf_counter_ns() - start),
    }


def worker(backend):
    torch.set_num_threads(1)
    opts = (
        {"workers": int(backend[-1])}
        if backend != "reference"
        else {"evolve": lambda z, m, _: numpy_paths(z, m), "pricing": reference}
    )
    p = np.array(json.loads((ROOT / "desk.json").read_text())["params"])
    nets = load_general()
    out = {}
    for i, m in enumerate(MODELS):
        rows = []
        for j in range(22):
            start = perf_counter_ns()
            d = dataset(m, 2048, 135000 + i, p, **opts)
            marked = perf_counter_ns()
            u = predictions(d, nets).mean(0)[:, :, None]
            inferred = perf_counter_ns()
            stats, l = evaluate(d, u, None, 40)
            end = perf_counter_ns()
            if j >= 2:
                rows.append(
                    [end - start, marked - start, inferred - marked, end - inferred]
                )
        times = np.array(rows) / 1e6
        out[m] = {
            "totalMs": rates(times[:, 0]),
            "stageMedianMs": np.median(times[:, 1:], axis=0).tolist(),
            "scores": stats,
            "loss": l.tolist(),
        }
    out["rssMiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1048576 if sys.platform == "darwin" else 1024
    )
    return out


def main():
    results = {
        k: json.loads(subprocess.check_output([sys.executable, __file__, k]))
        for k in ("reference", "cpp1", "cpp2", "cpp4")
    }
    for m in MODELS:
        ref = results["reference"][m]["loss"]
        for result in results.values():
            loss = result[m].pop("loss")
            np.testing.assert_allclose(loss, ref, rtol=1e-7, atol=1e-5)
            result[m]["maxError"] = float(np.max(abs(np.subtract(loss, ref))))
    summary = {
        "machine": platform.machine(),
        "system": platform.system(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matcher": matcher(),
        "results": results,
    }
    (ROOT / "pipeline.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(worker(sys.argv[1])))
    else:
        main()
