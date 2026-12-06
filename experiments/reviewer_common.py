"""Shared code of the reviewer checks B (exp_layerwise.py) and C (exp_value.py).

Dynamics of the trained or synthetic dot-product networks, run on far beyond the trained depth, in units of c
(features divided by sqrt c, inverse temperature log(t + t0)), as in exp_learned.py trained:

    att_t   alpha_ij ~ exp(<z_i^T J_t, z_j> log(t + t0)) over the closed neighbourhood
    update  z <- update_t(z, att_t z)

J_t may change with the layer (B: J_t = Js[min(t, len(Js) - 1)], so the last trained layer is repeated), and the update
may carry a value map and a residual connection (C). The observed limiting partition, the threshold-graph prediction
(margin_partition of exp_learned.py) and the edge-level error counts are the same as in exp_learned.py trained.
"""
import json
import math
import os
import platform
import subprocess
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from experiments.exp_learned import margin_partition, qk_step

T0_TRAINED = 11.0


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def run_meta():
    return dict(commit=git_commit(), host=platform.node(), machine=platform.machine(), python=platform.python_version(),
                started=time.strftime("%Y-%m-%d %H:%M:%S"))


def env_list(name, default, cast=int):
    v = os.environ.get(name)
    return list(default) if not v else [cast(x) for x in v.split(",")]


def csr_of(A):
    S = csr_matrix(A)
    S.sort_indices()
    return S.indptr.astype(np.int64), S.indices.astype(np.int64)


def make_task_data(exp, group, seed):
    from experiments import exp_longrange
    from experiments import exp_train
    if exp == "E6b":
        return exp_train.make_data(group, seed)
    A, X, y, tr, va, te, _ = exp_longrange.make_longrange(seed, **exp_longrange.VARIANTS[group])
    return A, X, y, tr, va, te


def task_groups():
    from experiments import exp_longrange
    from experiments import exp_train
    return [("E6b", g) for g in exp_train.REGIMES] + [("E7", g) for g in exp_longrange.VARIANTS]


def run_dynamics(Z0, Js, indptr, indices, t0, T, record=(), update=None, blowup=1e150):
    """T layers. Js: one score matrix (d, d) or a stack (L, d, d), layer t uses Js[min(t, L - 1)].
    update(Z, AZ) -> new Z (default: AZ). Stops early if the features leave [-blowup, blowup] or become non-finite.
    Returns (Z_last, rec, t_reached, max_norm_profile) where rec maps recorded layers to copies of Z."""
    Js = np.asarray(Js, dtype=np.float64)
    if Js.ndim == 2:
        Js = Js[None]
    Z = np.ascontiguousarray(Z0, dtype=np.float64).copy()
    buf = np.empty_like(Z)
    record = set(int(r) for r in record)
    rec = {0: Z.copy()} if 0 in record else {}
    norms = {0: float(np.abs(Z).max())}
    for t in range(T):
        J = Js[min(t, len(Js) - 1)]
        R = np.ascontiguousarray(Z @ J)
        qk_step(Z, R, indptr, indices, math.log(t + t0), buf)
        Znew = buf if update is None else np.ascontiguousarray(update(Z, buf), dtype=np.float64)
        mx = float(np.abs(Znew).max())
        if not np.isfinite(mx) or mx > blowup:
            return Z, rec, t, norms
        if update is None:
            Z, buf = buf, Z
        else:
            Z = Znew
        if t + 1 in record:
            rec[t + 1] = Z.copy()
        if (t + 1) & t == 0 or t + 1 == T:  # powers of two and the last layer
            norms[t + 1] = mx
    return Z, rec, T, norms


def edges_of(indptr, indices):
    n = len(indptr) - 1
    src = np.repeat(np.arange(n), np.diff(indptr))
    return src, indices, src != indices


def partition(Z, indptr, indices, tol):
    src, dst, _ = edges_of(indptr, indices)
    d = np.linalg.norm(Z[src] - Z[dst], axis=1)
    keep = d < tol
    n = len(indptr) - 1
    M = csr_matrix((np.ones(keep.sum()), (src[keep], dst[keep])), shape=(n, n))
    return connected_components(M, directed=False)[1]


def observed(ZT, Zhalf, Z0, indptr, indices, relative_to_final=False):
    """Limiting partition as in exp_learned.py trained: edges shorter than 1e-6 * scale merge, where scale is the median
    initial non-self edge length (relative_to_final: the RMS spread of the final features, for dynamics whose scale
    changes with depth). Returns (labels, labels_half, unresolved fraction, scale)."""
    src, dst, nonloop = edges_of(indptr, indices)
    if relative_to_final:
        scale = float(np.sqrt(((ZT - ZT.mean(0)) ** 2).sum(1).mean())) or 1.0
        scale_half = float(np.sqrt(((Zhalf - Zhalf.mean(0)) ** 2).sum(1).mean())) or 1.0
    else:
        d0 = np.linalg.norm(Z0[src] - Z0[dst], axis=1)[nonloop]
        scale = scale_half = float(np.median(d0)) if d0.size else 1.0
    tol = 1e-6 * scale
    dT = np.linalg.norm(ZT[src] - ZT[dst], axis=1)
    unres = float(((dT >= tol) & (dT <= 1e-2 * scale))[nonloop].mean())
    return partition(ZT, indptr, indices, tol), partition(Zhalf, indptr, indices, 1e-6 * scale_half), unres, scale


def prediction_stats(Zt1, J, indptr, indices, tau2, obs, rule, prefix):
    """Threshold-graph prediction at one layer against the observed partition."""
    from sklearn.metrics import adjusted_rand_score
    src, dst, nonloop = edges_of(indptr, indices)
    b = np.zeros(J.shape[0])
    pred = margin_partition(Zt1, J, b, indptr, indices, tau2, rule)
    ps = pred[src[nonloop]] != pred[dst[nonloop]]
    os_ = obs[src[nonloop]] != obs[dst[nonloop]]
    return {f"{prefix}_ari": float(adjusted_rand_score(pred, obs)), f"{prefix}_n": int(pred.max() + 1),
            f"{prefix}_false_persist": float((ps & ~os_).sum() / max(ps.sum(), 1)),
            f"{prefix}_false_merge": float((~ps & os_).sum() / max((~ps).sum(), 1))}


def pow2_upto(T):
    return {2 ** k for k in range(int(math.log2(max(T, 1))) + 1)} | {0}


def reverse_edges(indptr, indices):
    """rev[e] = index of the edge j -> i for edge e = i -> j (CSR order, symmetric pattern)."""
    src, dst, _ = edges_of(indptr, indices)
    pos = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(src, dst))}
    return np.array([pos[(int(b), int(a))] for a, b in zip(src, dst)], dtype=np.int64)


def log_attention(Z, J, indptr, indices, invT):
    """log alpha_ij of one layer, per edge in CSR order (computed in log space, no overflow)."""
    src, dst, _ = edges_of(indptr, indices)
    f = np.einsum("ek,ek->e", Z[src] @ J, Z[dst]) * invT
    starts = indptr[:-1]
    mx = np.maximum.reduceat(f, starts)
    lse = mx + np.log(np.add.reduceat(np.exp(f - mx[src]), starts))
    return f - lse[src]


def cut_balance(rec, Js, indptr, indices, t0, labels=None, rev=None):
    """Pairwise cut-balance of the attention matrices at the recorded layers: K_t = max over non-self edges of
    |log alpha_ij - log alpha_ji| (natural log). A bound K_t <= K for all t is the cut-balance condition
    alpha_ij <= e^K alpha_ji (Hendrickx-Tsitsiklis). With labels (the observed limiting partition) K is also reported
    over the edges inside clusters only (the edges with infinite flow). Returns a dict with K_t per layer for all edges
    ("all") and inside clusters ("in"), their maxima over the late layers t >= 16 ("max_all", "max_in"; the first
    layers, before clusters form, are excluded), and the least-squares slopes of both against log(t + t0) over t >= 16
    (about 0 when the ratios stay bounded, positive when they grow with depth)."""
    Js = np.asarray(Js, dtype=np.float64)
    if Js.ndim == 2:
        Js = Js[None]
    rev = reverse_edges(indptr, indices) if rev is None else rev
    src, dst, nonloop = edges_of(indptr, indices)
    inside = nonloop & (labels[src] == labels[dst]) if labels is not None else None
    res = {"all": {}, "in": {}}
    for t in sorted(rec):
        la = log_attention(rec[t], Js[min(t, len(Js) - 1)], indptr, indices, math.log(t + t0))
        d = np.abs(la - la[rev])
        res["all"][str(t)] = float(d[nonloop].max()) if nonloop.any() else 0.0
        if inside is not None:
            res["in"][str(t)] = float(d[inside].max()) if inside.any() else 0.0

    def slope(series):
        ts = [int(t) for t in series if int(t) >= 16]
        if len(ts) < 3:
            return float("nan")
        return float(np.polyfit(np.log(np.array(ts, dtype=float) + t0), [series[str(t)] for t in ts], 1)[0])

    res["slope_all"], res["slope_in"] = slope(res["all"]), slope(res["in"]) if res["in"] else float("nan")
    late = lambda series: max([v for t, v in series.items() if int(t) >= 16] or [float("nan")])
    res["max_all"], res["max_in"] = late(res["all"]), late(res["in"])  # over the late layers t >= 16
    return res


def readout_acc(Z, c, st, y, te):
    logits = (math.sqrt(c) * Z) @ st["Wout"].T + st["bout"]
    return float((logits.argmax(1)[te] == y[te]).mean())


def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def dump_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def select_best(rows, key):
    """Per key(row): the run with the best validation accuracy over the base and the alternative grid (ties go to the
    base grid), as summarize_train.merge does for the paper's tables."""
    best = {}
    for r in sorted(rows, key=lambda r: r["alt"]):
        k = key(r)
        if k not in best or r["val"] > best[k]["val"]:
            best[k] = r
    return list(best.values())


def write_csv(path, rows):
    import csv
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
