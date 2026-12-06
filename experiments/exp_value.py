"""Reviewer check C: value map and residual connection. Does the directed threshold rule still predict the limiting
partition when the attention layer has a value map W_V and/or a residual connection? There is no theory for this; the
check is empirical and should show where the rule holds and where it breaks.

Layer variants (qk_val in gnnlimit/models.py, W_V shared by all layers, scores as in qk_cool):
  orth       z <- Att(z) z W_V^T, W_V orthogonal
  free       z <- Att(z) z W_V^T, W_V unconstrained
  lazy       z <- (1 - alpha) z + alpha Att(z) z,          alpha in {0.25, 0.5}
  lazy_free  z <- (1 - alpha) z + alpha Att(z) z W_V^T,    alpha = 0.5
  res        z <- z + Att(z) z W_V^T                        (W_V = 0 at initialisation)
The baseline z <- Att(z) z is qk_cool (results/qk_states, analysed in results/learned_trained.json); it is not retrained.

Modes:
  synthetic  C0, no training: the E9 contextual SBM (4 x 150 nodes, sigma = 0.3, shift nu in {0, 1.5}, J = 2I + 0.3 G) with fixed random value
             maps (orthogonal; I + eta G raw and spectrally normalised; lazy; residual w I; scalar w I with w near 1,
             where w > 1 should freeze and w < 1 merge), 4000 layers; plus the cut-balance of the attention matrices
  train      C: the qk_cool protocol of exp_train_qk.py for every variant; states go to results/value_states/
  analyze    C: every selected network run to 4000 layers with its own update rule; the rule at t1 in {0, 5, 20, K}
             against the observed partition (edges shorter than 1e-6 x the RMS spread of the final features merge)
  summary    results/value_summary.csv and results/value_summary.md

Usage: python -m experiments.exp_value synthetic|train|analyze|summary
Env: WORKERS, RV_DEPTHS, RV_SEEDS, RV_GROUPS, RV_SMOKE, RV_SUFFIX as in exp_layerwise.py; RV_VARIANTS (e.g. orth,lazy0.5,res).
"""
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from experiments import reviewer_common as rc

SMOKE = os.environ.get("RV_SMOKE") == "1"
SFX = "_smoke" if SMOKE else os.environ.get("RV_SUFFIX", "")
DEPTHS = rc.env_list("RV_DEPTHS", [2, 4] if SMOKE else [8, 16, 32, 64])
SEEDS = rc.env_list("RV_SEEDS", [0] if SMOKE else range(5))
ALL_VARIANTS = [("orth", 0.5), ("free", 0.5), ("lazy", 0.25), ("lazy", 0.5), ("lazy_free", 0.5), ("res", 0.5)]
T_RUN = 60 if SMOKE else 4000
T1S = (0, 5, 20)
OUT_TRAIN = f"results/value_train{SFX}.json"
OUT_TRAINED = f"results/value_trained{SFX}.json"
OUT_SYN = f"results/value_synthetic{SFX}.json"
STATES = f"results/value_states{SFX}"
MODEL = "qk_val"
T0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - T0:8.1f}s] {msg}", flush=True)


def vname(variant, alpha):
    """lazy and lazy_free carry their alpha in the name (lazy0.25); alpha is unused by the other variants."""
    return f"{variant}{alpha:g}" if variant.startswith("lazy") else variant


def variants():
    v = ALL_VARIANTS
    if os.environ.get("RV_VARIANTS"):
        want = set(os.environ["RV_VARIANTS"].split(","))
        v = [x for x in v if vname(*x) in want]
    return [x for x in v if vname(*x) in ("orth", "lazy0.25", "res")] if SMOKE else v


def groups():
    g = rc.task_groups()
    if os.environ.get("RV_GROUPS"):
        want = {tuple(x.split(":")) for x in os.environ["RV_GROUPS"].split(",")}
        g = [x for x in g if x in want]
    return g[:1] if SMOKE else g


def state_path(exp, group, K, seed, alt, variant, alpha):
    return os.path.join(STATES, f"{exp}__{group}__K{K}__s{seed}__{'alt' if alt else 'base'}__{vname(variant, alpha)}.npz")


def update_rule(variant, alpha, WV=None):
    """z_{t+1} from z_t and Att(z_t) z_t (numpy rows; the value map acts as z -> z W_V^T, like torch.nn.Linear)."""
    if variant in ("orth", "free"):
        return lambda Z, AZ: AZ @ WV.T
    if variant == "lazy":
        return lambda Z, AZ: (1 - alpha) * Z + alpha * AZ
    if variant == "lazy_free":
        return lambda Z, AZ: (1 - alpha) * Z + alpha * (AZ @ WV.T)
    if variant == "res":
        return lambda Z, AZ: Z + AZ @ WV.T
    if variant == "none":
        return None
    raise ValueError(variant)


def sv(WV):
    return [] if WV is None else [float(v) for v in np.linalg.svd(WV, compute_uv=False)]


# ---------------------------------------------------------------------------------------------------------------
# C0: synthetic
# ---------------------------------------------------------------------------------------------------------------
SYN_CELLS = [("none", 0.0, None), ("orth", 0.0, None)] + \
            [("free", 0.0, eta) for eta in (0.03, 0.1, 0.3)] + [("free_sn", 0.0, eta) for eta in (0.03, 0.1, 0.3)] + \
            [("lazy", a, None) for a in (0.25, 0.5)] + [("res", 0.0, w) for w in (0.05, 0.2)] + \
            [("scale", 0.0, w) for w in (0.98, 0.995, 1.0, 1.005, 1.02)]
SYN_SIGMA, SYN_SHIFTS = 0.3, (0.0, 1.5)
SYN_SEEDS = range(2 if SMOKE else 5)


def synthetic_task(variant, alpha, eta, shift, seed, kap):
    from sklearn.metrics import adjusted_rand_score
    from gnnlimit import full
    from experiments import exp_learned as el
    rng = np.random.default_rng(50_000 + 1000 * seed + int(100 * shift))  # the graphs and features of B0
    nb = 40 if SMOKE else el.GNB
    indptr, indices, y = full.sbm([nb] * el.GK, el.GPIN, el.GPOUT, rng)
    n, P = len(y), el.GP
    t0 = n + 2.0
    mu = np.zeros((el.GK, P))
    mu[np.arange(el.GK), np.arange(el.GK)] = el.GDELTA / math.sqrt(2)
    v = np.zeros(P)
    v[0] = shift
    Z0 = mu[y] + SYN_SIGMA * rng.standard_normal((n, P)) + v
    G = rng.standard_normal((P, P))
    J = 2.0 * np.eye(P) + 0.3 * G / np.linalg.norm(G, 2)
    G2 = np.random.default_rng(80_000 + seed).standard_normal((P, P))
    WV, kind = None, variant
    if variant == "orth":
        WV = np.linalg.qr(G2)[0]
    elif variant in ("free", "free_sn"):
        WV = np.eye(P) + eta * G2 / np.linalg.norm(G2, 2)
        if variant == "free_sn":
            WV /= np.linalg.norm(WV, 2)
        kind = "free"
    elif variant == "res":
        WV = eta * np.eye(P)
    elif variant == "scale":  # z <- w Att(z) z: by the critical-schedule argument w > 1 freezes, w < 1 merges
        WV, kind = eta * np.eye(P), "free"
    upd = update_rule(kind, alpha, WV)
    rec_t = set(T1S) | {T_RUN // 2, T_RUN - 1} | rc.pow2_upto(T_RUN - 1)
    ZT, rec, reached, norms = rc.run_dynamics(Z0, J, indptr, indices, t0, T_RUN, record=rec_t, update=upd)
    Zhalf = rec.get(T_RUN // 2, ZT)
    if variant == "scale":  # undo the scalar exactly: Z_t / w^t, then the partition at the initial scale
        th = T_RUN // 2 if T_RUN // 2 in rec else reached
        obs, obs_half, unres, scale = rc.observed(ZT / eta ** reached, Zhalf / eta ** th, Z0, indptr, indices)
    else:
        obs, obs_half, unres, scale = rc.observed(ZT, Zhalf, Z0, indptr, indices, relative_to_final=True)
    row = dict(variant=variant, alpha=alpha, eta=eta, shift=shift, sigma=SYN_SIGMA, seed=seed, n=n, t0=t0, reached=reached, diverged=reached < T_RUN,
               n_obs=int(obs.max() + 1), unresolved=unres, stable=float(adjusted_rand_score(obs, obs_half)),
               ari_labels=float(adjusted_rand_score(y, obs)), sv_WV=sv(WV), max_abs_feature=norms)
    row["cut_balance"] = rc.cut_balance({t: rec[t] for t in rc.pow2_upto(T_RUN - 1) if t in rec},
                                        J, indptr, indices, t0, labels=obs)
    for t1 in T1S:
        if t1 in rec:
            for rule in ("minp", "sym"):
                row.update(rc.prediction_stats(rec[t1], J, indptr, indices, kap[t1] ** 2, obs, rule, f"{rule}_t{t1}"))
    return row


def run_synthetic():
    from gnnlimit.core import kappa_estimate
    from experiments import exp_learned as el
    n = el.GK * (40 if SMOKE else el.GNB)
    kap = {t1: kappa_estimate(n + 2.0 + t1, T=10**6) for t1 in T1S}
    log(f"kappa(t0 + t1) = {kap}")
    rows = []
    for shift, (variant, alpha, eta) in [(sh, c) for sh in SYN_SHIFTS for c in SYN_CELLS]:
        for seed in SYN_SEEDS:
            rows.append(synthetic_task(variant, alpha, eta, shift, seed, kap))
        last = rows[-len(SYN_SEEDS):]
        ari = lambda k: np.mean([r[k] for r in last if k in r]) if any(k in r for r in last) else float("nan")
        log(f"shift={shift:<4g} {variant:8s} alpha={alpha:<4g} eta/w={eta if eta is not None else '-'}: n_obs "
            f"{np.mean([r['n_obs'] for r in last]):6.1f}, unresolved {np.mean([r['unresolved'] for r in last]):.3f}, "
            f"diverged {sum(r['diverged'] for r in last)}/{len(last)}, ARI minp t0/5/20 "
            + "/".join(f"{ari(f'minp_t{t}_ari'):.3f}" for t in T1S)
            + f", ARI(obs, labels) {np.mean([r['ari_labels'] for r in last]):.3f}"
            + f", cut-balance K all/in-cluster {np.mean([r['cut_balance']['max_all'] for r in last]):.1f}/"
            + f"{np.mean([r['cut_balance']['max_in'] for r in last]):.1f}")
        rc.dump_json(OUT_SYN, dict(kappa=kap, meta=rc.run_meta(), rows=rows))


# ---------------------------------------------------------------------------------------------------------------
# C: training
# ---------------------------------------------------------------------------------------------------------------
def train_task(args):
    exp, group, K, seed, alt, variant, alpha = args
    import torch
    torch.set_num_threads(1)
    from gnnlimit.models import Graph, fit_tuned
    A, X, y, tr, va, te = rc.make_task_data(exp, group, seed)
    r = fit_tuned(MODEL, K, X, y, tr, va, te, Graph(A), seed, alt=alt, opts=dict(variant=variant, alpha=alpha))
    st = r.pop("state", None)
    if st is not None:
        np.savez(state_path(exp, group, K, seed, alt, variant, alpha), **st)
    r.update(model=MODEL, variant=variant, alpha=alpha, vname=vname(variant, alpha), depth=K, seed=seed, exp=exp,
             group=group, device="cpu", host=rc.run_meta()["host"], commit=rc.git_commit())
    return r


def run_train():
    os.makedirs(STATES, exist_ok=True)
    tasks = [(exp, g, K, s, alt, v, a) for exp, g in groups() for K in DEPTHS for s in SEEDS for alt in (False, True)
             for v, a in variants()]
    rows = rc.load_json(OUT_TRAIN, [])
    done = {(r["exp"], r["group"], r["depth"], r["seed"], r["alt"], r["variant"], r["alpha"]) for r in rows}
    tasks = [t for t in tasks if t not in done]
    tasks.sort(key=lambda t: t[2], reverse=True)
    log(f"train: {len(rows)} done, {len(tasks)} to run, commit {rc.git_commit()}")
    with Pool(int(os.environ.get("WORKERS", 3))) as pool:
        for i, row in enumerate(pool.imap_unordered(train_task, tasks)):
            rows.append(row)
            rc.dump_json(OUT_TRAIN, rows)
            log(f"{i + 1}/{len(tasks)} {row['exp']} {row['group']} K={row['depth']} s={row['seed']} alt={row['alt']} "
                f"{row['vname']}: val {row['val']:.3f} test {row['test']:.3f} c {row.get('c', float('nan')):.3g} "
                f"({row['seconds_total']:.0f}s)")


# ---------------------------------------------------------------------------------------------------------------
# C: analysis
# ---------------------------------------------------------------------------------------------------------------
def analyze_task(row, kap):
    from sklearn.metrics import adjusted_rand_score
    exp, group, K, seed = row["exp"], row["group"], row["depth"], row["seed"]
    variant, alpha = row["variant"], row["alpha"]
    st = np.load(state_path(exp, group, K, seed, row["alt"], variant, alpha))
    A, X, y, tr, va, te = rc.make_task_data(exp, group, seed)
    indptr, indices = rc.csr_of(A)
    c, J = float(st["c"]), st["J"]
    WV = st["WV"] if "WV" in st.files else None
    Z0 = st["z0"] / math.sqrt(c)
    t1s = sorted(set(T1S) | {K})
    ts = time.monotonic()
    ZT, rec, reached, norms = rc.run_dynamics(Z0, J, indptr, indices, rc.T0_TRAINED, T_RUN,
                                              record=set(t1s) | {T_RUN // 2, T_RUN - 1} | rc.pow2_upto(T_RUN - 1),
                                              update=update_rule(variant, alpha, WV))
    Zhalf = rec.get(T_RUN // 2, ZT)
    obs, obs_half, unres, scale = rc.observed(ZT, Zhalf, Z0, indptr, indices, relative_to_final=True)
    Js = (J + J.T) / 2
    out = dict(exp=exp, group=group, depth=K, seed=seed, alt=row["alt"], variant=variant, alpha=alpha,
               vname=vname(variant, alpha), test_reported=row["test"], val=row["val"],
               test_at_K=rc.readout_acc(rec[K], c, st, y, te) if K in rec else None,
               test_at_T=rc.readout_acc(ZT, c, st, y, te), reached=reached, diverged=reached < T_RUN,
               n_obs=int(obs.max() + 1), unresolved=unres, stable=float(adjusted_rand_score(obs, obs_half)),
               ari_labels=float(adjusted_rand_score(y, obs)), last_step=float(np.abs(ZT - rec.get(T_RUN - 1, ZT)).max()),
               c=c, J_sym_min=float(np.linalg.eigvalsh(Js).min()), J_antisym_norm=float(np.linalg.norm((J - J.T) / 2, 2)),
               sv_WV=sv(WV), max_abs_feature=norms, final_rms_spread=scale)
    out["cut_balance"] = rc.cut_balance(
        {t: rec[t] for t in rc.pow2_upto(reached) if t in rec}, J, indptr, indices, rc.T0_TRAINED, labels=obs)
    for t1 in t1s:
        if t1 not in rec:
            continue
        for rule in ("minp", "sym"):
            out.update(rc.prediction_stats(rec[t1], J, indptr, indices, kap[t1] ** 2, obs, rule, f"{rule}_t{t1}"))
    out["seconds"] = time.monotonic() - ts
    return out


def run_analyze():
    from gnnlimit.core import kappa_estimate
    train_rows = rc.load_json(OUT_TRAIN, [])
    key = lambda r: (r["exp"], r["group"], r["depth"], r["seed"], r["variant"], r["alpha"])
    sel = rc.select_best(train_rows, key=key)
    sel = [r for r in sel if os.path.exists(state_path(r["exp"], r["group"], r["depth"], r["seed"], r["alt"], r["variant"], r["alpha"]))]
    kap = {t1: kappa_estimate(rc.T0_TRAINED + t1, T=10**6) for t1 in sorted(set(T1S) | {r["depth"] for r in sel})}
    log(f"analyze: {len(sel)} selected networks; kappa(11 + t1) = {kap}")
    data = rc.load_json(OUT_TRAINED, dict(rows=[]))
    done = {key(r) for r in data["rows"]}
    for r in sorted(sel, key=key):
        if key(r) in done:
            continue
        o = analyze_task(r, kap)
        data["rows"].append(o)
        data.update(kappa={str(k): v for k, v in kap.items()}, T=T_RUN, meta=rc.run_meta())
        rc.dump_json(OUT_TRAINED, data)
        get = lambda k: f"{o[k]:.2f}" if k in o else "--"
        log(f"{o['exp']} {o['group']:18s} K={o['depth']:3d} s={o['seed']} {o['vname']:12s}: test {o['test_reported']:.3f} "
            f"(at {T_RUN} {o['test_at_T']:.3f}), clusters {o['n_obs']}, unres {o['unresolved']:.2f}, "
            f"{'DIVERGED at ' + str(o['reached']) + ', ' if o['diverged'] else ''}sv(W_V) "
            f"{(f'{min(o['sv_WV']):.2f}-{max(o['sv_WV']):.2f}') if o['sv_WV'] else '-'}, ARI minp t0/5/20/K "
            + "/".join(get(f"minp_t{t}_ari") for t in sorted(set(T1S) | {o['depth']})))


# ---------------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------------
def run_summary():
    data = rc.load_json(OUT_TRAINED, dict(rows=[]))
    long = []
    for o in data["rows"]:
        for t1 in sorted(set(T1S) | {o["depth"]}):
            for rule in ("minp", "sym"):
                p = f"{rule}_t{t1}"
                if f"{p}_ari" not in o:
                    continue
                long.append(dict(experiment="C", task=f"{o['exp']}:{o['group']}", variant=o["vname"], seed=o["seed"],
                                 alt=o["alt"], depth_K=o["depth"], depth_T=data.get("T"), reached=o["reached"],
                                 diverged=o["diverged"], t1=t1, rule=rule,
                                 sv_max_WV=max(o["sv_WV"]) if o["sv_WV"] else None,
                                 sv_min_WV=min(o["sv_WV"]) if o["sv_WV"] else None, J_sym_min=o["J_sym_min"],
                                 ari_pred_vs_T=o[f"{p}_ari"], false_persist=o[f"{p}_false_persist"],
                                 false_merge=o[f"{p}_false_merge"], n_clusters_pred=o[f"{p}_n"], n_clusters_T=o["n_obs"],
                                 unresolved=o["unresolved"], stable=o["stable"], acc_test_reported=o["test_reported"],
                                 acc_test_K=o["test_at_K"], acc_test_T=o["test_at_T"],
                                 cut_balance_max=o["cut_balance"]["max_all"], cut_balance_in_max=o["cut_balance"]["max_in"],
                                 cut_balance_slope=o["cut_balance"]["slope_all"], cut_balance_in_slope=o["cut_balance"]["slope_in"]))
    rc.write_csv(f"results/value_summary{SFX}.csv", long)
    lines = ["# C: value map and residual", "",
             f"Mean ARI of the directed rule (minp) against the partition after {data.get('T')} layers; networks with "
             "unresolved < 0.05 and no divergence only (counts of the others in the last columns).", "",
             "| variant | networks | sv(W_V) median max | t1=0 | t1=5 | t1=20 | t1=K | acc K | acc T | unresolved | diverged |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for vn in sorted({o["vname"] for o in data["rows"]}):
        allv = [o for o in data["rows"] if o["vname"] == vn]
        g = [o for o in allv if o["unresolved"] < 0.05 and not o["diverged"]]
        m = lambda k: np.mean([o[k] for o in g if o.get(k) is not None]) if g else float("nan")
        mk = np.mean([o[f"minp_t{o['depth']}_ari"] for o in g]) if g else float("nan")
        svm = np.median([max(o["sv_WV"]) for o in allv if o["sv_WV"]]) if any(o["sv_WV"] for o in allv) else float("nan")
        lines.append(f"| {vn} | {len(g)} | {svm:.3f} | {m('minp_t0_ari'):.3f} | {m('minp_t5_ari'):.3f} | {m('minp_t20_ari'):.3f} | "
                     f"{mk:.3f} | {m('test_at_K'):.3f} | {m('test_at_T'):.3f} | "
                     f"{sum(o['unresolved'] >= 0.05 for o in allv)} | {sum(o['diverged'] for o in allv)} |")
    tied = rc.load_json("results/learned_trained.json", dict(rows=[]))["rows"]
    tied = [o for o in tied if o["depth"] in DEPTHS and o["seed"] in SEEDS and o["unresolved"] < 0.05
            and (o["exp"], o["group"]) in set(groups())]
    if tied:
        m = lambda k: np.mean([o[k] for o in tied])
        lines.append(f"| none (qk_cool) | {len(tied)} | -- | {m('minp_ari_t0'):.3f} | {m('minp_ari_t5'):.3f} | "
                     f"{m('minp_ari_t20'):.3f} | -- | {m('test_at_K'):.3f} | {m('test_at_T'):.3f} | -- | -- |")
    open(f"results/value_summary{SFX}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["synthetic"]:
        globals()[f"run_{mode}"]()
    log("done")
