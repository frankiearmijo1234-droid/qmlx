"""Benchmark qmlx: time per gate as a function of qubit count.

Runs a fixed-depth random circuit at varying n and reports:
- wall time per gate
- peak memory (state vector size)
- backend in use

Usage:
    python benchmarks/benchmark.py             # auto-detect backend
    QMLX_BACKEND=numpy python benchmarks/benchmark.py
    python benchmarks/benchmark.py --max-qubits 20

This is the script you run to populate the benchmark table in the README.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from qmlx import Circuit, backend


def random_circuit(n_qubits: int, n_layers: int, seed: int = 0) -> Circuit:
    """A simple random circuit: each layer has H, RX(theta), RZ(theta) on
    every qubit, then a ladder of CNOTs."""
    rng = np.random.default_rng(seed)
    c = Circuit(n_qubits)
    for _ in range(n_layers):
        for q in range(n_qubits):
            c.h(q)
            c.rx(float(rng.uniform(0, 2 * math.pi)), q)
            c.rz(float(rng.uniform(0, 2 * math.pi)), q)
        for q in range(n_qubits - 1):
            c.cnot(q, q + 1)
    return c


def benchmark(n_qubits: int, n_layers: int = 5, warmup: int = 1, runs: int = 3) -> dict:
    times = []
    n_ops = None
    for run_idx in range(warmup + runs):
        gc.collect()
        c = random_circuit(n_qubits, n_layers, seed=run_idx)
        n_ops = len(c.ops)
        t0 = time.perf_counter()
        sv = c.run()
        # Force materialization (matters for MLX lazy evaluation)
        _ = sv.state_numpy()
        t1 = time.perf_counter()
        if run_idx >= warmup:
            times.append(t1 - t0)
    times = np.array(times)
    state_bytes = (2**n_qubits) * 8  # complex64 = 8 bytes
    return {
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "n_ops": n_ops,
        "mean_s": float(times.mean()),
        "std_s": float(times.std()),
        "min_s": float(times.min()),
        "us_per_op": float(times.mean() / n_ops * 1e6),
        "state_mb": state_bytes / (1024**2),
        "backend": backend.name(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-qubits", type=int, default=4)
    ap.add_argument("--max-qubits", type=int, default=18)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--out", type=str, default="benchmarks/results.json")
    args = ap.parse_args()

    print(f"qmlx benchmark | backend = {backend.name()}")
    print(f"{'n':>3}  {'ops':>5}  {'mean(s)':>10}  {'us/op':>9}  {'state':>10}")
    print("-" * 50)

    results = []
    for n in range(args.min_qubits, args.max_qubits + 1):
        try:
            r = benchmark(n, n_layers=args.layers)
        except MemoryError:
            print(f"{n:>3}  -- out of memory --")
            break
        results.append(r)
        print(f"{r['n_qubits']:>3}  {r['n_ops']:>5}  {r['mean_s']:>10.4f}  "
              f"{r['us_per_op']:>9.1f}  {r['state_mb']:>8.2f} MB")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
