"""Swappable engines: correctness, swappability, and a head-to-head benchmark.

The same optimizer and objective code runs on three interchangeable engines:

    system_a        scalar-level graph nodes, tensors as nested lists (the default)
    system_b        tensor-level graph nodes, still pure-Python nested lists
    system_b_numpy  tensor-level graph nodes backed by NumPy ndarrays (optional)

Reading the benchmark two ways isolates two independent wins:

    A  vs  B         coarser graph nodes, WITHOUT vectorization (graph granularity)
    B  vs  B-NumPy   vectorization, holding the tensor-node idea fixed

Run:  python3 examples/04_engines_benchmark.py
(NumPy is optional; without it the two NumPy rows are simply skipped.)
"""

import os
import sys
import time
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiny_learner.engines import get_engine, make_adam_gd, AdamConfig


# --- Which engines are available? NumPy engine is optional. ---
ENGINE_NAMES = ["system_a", "system_b"]
try:
    get_engine("system_b_numpy")
    ENGINE_NAMES.append("system_b_numpy")
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


# --- Small helpers to read scalars/params out of any engine's representation. ---

def to_float(engine, x):
    """Pull a Python float out of an engine value (dual, tensor, or number)."""
    r = engine.get_r(x)
    if hasattr(r, "data"):        # NumPy engine: FlatTensor
        return float(r.data)
    return float(r)


def show_params(engine, params):
    """Render a list of trained params as plain Python numbers/lists."""
    out = []
    for p in params:
        r = engine.get_r(p)
        out.append(r.data.tolist() if hasattr(r, "data") else r)
    return out


# ======================================================================
# 1. Correctness: nabla of f(theta) = theta0**2 + 3*theta0 at 2.0 -> 7.0
# ======================================================================

def check_correctness():
    print("1. Correctness  --  d/dtheta0 (theta0^2 + 3*theta0) at 2.0, expect 7.0")
    for name in ENGINE_NAMES:
        e = get_engine(name)

        def f(theta):
            t0 = theta[0]
            return e.tadd(e.tsqr(t0), e.tmul(3.0, t0))

        grad = e.nabla(f, [2.0])
        print(f"   {name:<16} nabla = {float(grad[0]):.4f}")
    print()


# ======================================================================
# 2. Swappability: fit the plane task with make_adam_gd on each engine
# ======================================================================

PLANE_XS = [[1.0, 2.05], [1.0, 3.0], [2.0, 2.0], [2.0, 3.9], [3.0, 6.13], [4.0, 8.09]]
PLANE_W, PLANE_B = [3.0, 2.0], 1.0
PLANE_YS = [PLANE_W[0] * a + PLANE_W[1] * b + PLANE_B for a, b in PLANE_XS]
PLANE_CONFIG = AdamConfig(lr=0.1, revs=1000)


def make_plane_objective(engine):
    """L2 loss for pred = ws . x + b, batched over all samples (uniform code)."""
    def objective(theta):
        ws, b = theta
        pred = engine.tadd(engine.dot(ws, PLANE_XS), b)
        err = engine.tsub(PLANE_YS, pred)
        return engine.tsum(engine.tsqr(err))
    return objective


def check_swappability():
    print("2. Swappability  --  fit plane (w=[3,2], b=1) with make_adam_gd, expect ~same")
    for name in ENGINE_NAMES:
        e = get_engine(name)
        fit = make_adam_gd(e)
        history = fit(make_plane_objective(e), [[0.0, 0.0], 0.0], PLANE_CONFIG)
        ws, b = show_params(e, history[-1])
        ws = [round(v, 4) for v in ws]
        print(f"   {name:<16} ws = {ws}, b = {round(float(b), 4)}")
    print()


# ======================================================================
# 3. Benchmark: SMALL (plane fit) and SCALING (linear map) tasks
# ======================================================================

SMALL_REVS = 1000

# Scaling task: fit an N_out x N_in linear map W to synthetic data.
N = 30           # W is N x N
SAMPLES = 20     # number of (x, y) pairs
SCALE_REVS = 100
SCALE_CONFIG = AdamConfig(lr=0.01, revs=SCALE_REVS)


def make_scaling_data():
    rng = random.Random(0)
    W_true = [[rng.uniform(-1, 1) for _ in range(N)] for _ in range(N)]
    xs = [[rng.uniform(-1, 1) for _ in range(N)] for _ in range(SAMPLES)]
    ys = [[sum(W_true[i][j] * x[j] for j in range(N)) for i in range(N)] for x in xs]
    return xs, ys


def make_scaling_objective(engine, xs, ys):
    """Fit a 30x30 linear map. Pure engines loop per output row (no vectorization);
    the NumPy engine does one matmul over the whole batch (vectorized)."""
    if hasattr(engine, "matmul"):
        import numpy as np
        X = np.array(xs).T          # (N_in, SAMPLES)
        Y = np.array(ys).T          # (N_out, SAMPLES)

        def objective(theta):
            W = theta[0]
            pred = engine.matmul(W, X)             # (N_out, SAMPLES)
            err = engine.tsub(Y, pred)
            return engine.tsum(engine.tsum(engine.tsqr(err)))

        return objective, [[[0.0] * N for _ in range(N)]]

    # Pure-Python engines: each output row is a parameter; dot is batched over
    # samples but stays inside single tensor-nodes (no Python lists of duals).
    def objective(theta):
        acc = 0.0
        for i, row in enumerate(theta):
            y_i = [ys[s][i] for s in range(SAMPLES)]   # target output i, all samples
            pred_i = engine.dot(row, xs)               # (SAMPLES,) predictions
            acc = engine.tadd(acc, engine.tsum(engine.tsqr(engine.tsub(y_i, pred_i))))
        return acc

    return objective, [[0.0] * N for _ in range(N)]


def time_fit(engine, objective, init_theta, config):
    """One warmup run, then a timed run of `config.revs` revisions."""
    fit = make_adam_gd(engine)
    warmup = AdamConfig(lr=config.lr, revs=3)
    fit(objective, init_theta, warmup)                 # warm caches / JIT-free warmup
    start = time.perf_counter()
    fit(objective, init_theta, config)
    return time.perf_counter() - start


def run_benchmark():
    print("3. Benchmark  --  time.perf_counter, one warmup run then a timed run")
    print(f"   SMALL   : plane fit (2 params), Adam, {SMALL_REVS} revs")
    print(f"   SCALING : fit {N}x{N} linear map, {SAMPLES} samples, Adam, "
          f"{SCALE_REVS} revs")
    print()

    xs, ys = make_scaling_data()
    results = {}
    for name in ENGINE_NAMES:
        e = get_engine(name)

        small_obj = make_plane_objective(e)
        small_cfg = AdamConfig(lr=PLANE_CONFIG.lr, revs=SMALL_REVS)
        small_t = time_fit(e, small_obj, [[0.0, 0.0], 0.0], small_cfg)

        scale_obj, scale_init = make_scaling_objective(e, xs, ys)
        scale_t = time_fit(e, scale_obj, scale_init, SCALE_CONFIG)

        results[name] = (small_t, scale_t)

    # Results table.
    header = f"   {'engine':<16}{'SMALL (s)':>14}{'SCALING (s)':>16}"
    print(header)
    print("   " + "-" * (len(header) - 3))
    for name in ENGINE_NAMES:
        small_t, scale_t = results[name]
        print(f"   {name:<16}{small_t:>14.4f}{scale_t:>16.4f}")
    print()

    # Interpretation: the two wins the benchmark isolates.
    if "system_a" in results and "system_b" in results:
        a, b = results["system_a"][1], results["system_b"][1]
        print(f"   A / B      (graph-granularity win, no vectorization): {a / b:6.2f}x")
    if HAVE_NUMPY and "system_b" in results:
        b, bn = results["system_b"][1], results["system_b_numpy"][1]
        print(f"   B / B-NumPy(vectorization win)                     : {b / bn:6.2f}x")
    if not HAVE_NUMPY:
        print("   (NumPy not installed: system_b_numpy rows skipped.)")
    print()


if __name__ == "__main__":
    print("=" * 70)
    print("Tiny Learner -- swappable engines benchmark")
    print("=" * 70)
    print()
    check_correctness()
    check_swappability()
    run_benchmark()
