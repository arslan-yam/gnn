"""Reviewer check B: layer-dependent scores. Does the directed threshold rule still predict the limiting partition when
every layer has its own W_Q, W_K? (Model scope, Sec. 10: the theory assumes one score shared by all layers.)

Modes:
  synthetic  B0, no training: the E9 contextual SBM (exp_learned.py graphs, 4 x 150 nodes, sigma = 0.3, features shifted
             by nu e_1 with nu in {0, 1.5}) under scores J_t = J + 2 eta (t + 1)^(-p) H_t, J = 2I + 0.3 G, with fresh
             Gaussian H_t (unit spectral norm) in every layer, 4000 layers;
             the rule at t1 in {0, 5, 20} with the layer's own score J_{t1} and with the mean score J
  train      B1: the qk_cool protocol of exp_train_qk.py (E6b regimes and E7 rings, both grids of 4 configurations)
             for qk_untied (own W_Q, W_K per layer, identity init) with drift penalty lam; states go to
             results/layerwise_states/
  analyze    B1: every selected network (best validation over the two grids, as in the paper's tables) is run to
             4000 layers with its own layer scores, the last trained layer repeated beyond depth K; the rule at
             t1 in {0, 5, 20, K} with J_{t1} ("own") and with J_{K-1} ("last"), against the observed partition
  summary    results/layerwise_summary.csv (one row per network, t1, score choice and rule) and
             results/layerwise_summary.md (means by lam and t1, with the tied networks of learned_trained.json)

Usage: python -m experiments.exp_layerwise synthetic|train|analyze|summary
Env: WORKERS (train, default 3), RV_DEPTHS (default 8,16,32,64), RV_SEEDS (default 0..4), RV_LAMS (default 0,1e-3,1e-2,1e-1),
     RV_GROUPS (e.g. E6b:heterophilous,E7:sparse_cross), RV_SMOKE=1 (tiny settings, *_smoke files),
     RV_SUFFIX (appended to every output name, e.g. _hpc).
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
LAMS = rc.env_list("RV_LAMS", [0.0, 1e-2] if SMOKE else [0.0, 1e-3, 1e-2, 1e-1], float)
T_RUN = 60 if SMOKE else 4000
T1S = (0, 5, 20)
OUT_TRAIN = f"results/layerwise_train{SFX}.json"
OUT_TRAINED = f"results/layerwise_trained{SFX}.json"
OUT_SYN = f"results/layerwise_synthetic{SFX}.json"
STATES = f"results/layerwise_states{SFX}"
MODEL = "qk_untied"
T0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - T0:8.1f}s] {msg}", flush=True)


def groups():
    g = rc.task_groups()
    if os.environ.get("RV_GROUPS"):
        want = {tuple(x.split(":")) for x in os.environ["RV_GROUPS"].split(",")}
        g = [x for x in g if x in want]
    if SMOKE:
        g = g[:1]
    return g


def state_path(exp, group, K, seed, alt, lam):
    return os.path.join(STATES, f"{exp}__{group}__K{K}__s{seed}__{'alt' if alt else 'base'}__lam{lam:g}.npz")


# ---------------------------------------------------------------------------------------------------------------
# B0: synthetic
# ---------------------------------------------------------------------------------------------------------------
SYN_SIGMA, SYN_SHIFTS = 0.3, (0.0, 1.5)
SYN_ETAS, SYN_PS, SYN_SEEDS = (0.0, 0.1, 0.3, 1.0), (0.0, 0.5, 1.0, 2.0), range(2 if SMOKE else 5)


def synthetic_task(eta, p, shift, seed, kap):
    from sklearn.metrics import adjusted_rand_score
    from gnnlimit import full
    from experiments import exp_learned as el
    rng = np.random.default_rng(50_000 + 1000 * seed + int(100 * shift))  # same graph and features for every (eta, p)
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
    H = np.random.default_rng(70_000 + 1000 * seed + int(1000 * eta) + int(10 * p)).standard_normal((T_RUN, P, P))
    H /= np.linalg.norm(H, 2, axis=(1, 2))[:, None, None]
    scale = 2.0 * eta * (np.arange(T_RUN) + 1.0) ** (-p)
    Js = J[None] + scale[:, None, None] * H
    ZT, rec, reached, _ = rc.run_dynamics(Z0, Js, indptr, indices, t0, T_RUN,
                                          record=set(T1S) | {T_RUN // 2, T_RUN - 1} | rc.pow2_upto(T_RUN - 1))
    obs, unres = full.observed_partition(ZT, indptr, indices)
    obs_half, _ = full.observed_partition(rec.get(T_RUN // 2, ZT), indptr, indices)
    Jsym_min = np.linalg.eigvalsh((Js + Js.transpose(0, 2, 1)) / 2)[:, 0]
    row = dict(eta=eta, p=p, shift=shift, sigma=SYN_SIGMA, seed=seed, n=n, t0=t0, reached=reached, n_obs=int(obs.max() + 1), unresolved=unres,
               stable=float(adjusted_rand_score(obs, obs_half)), ari_labels=float(adjusted_rand_score(y, obs)),
               last_step=float(np.abs(ZT - rec.get(T_RUN - 1, ZT)).max()), Jsym_min_over_layers=float(Jsym_min.min()),
               drift_mean=float(np.mean(np.linalg.norm(np.diff(Js, axis=0), axis=(1, 2)) / np.linalg.norm(Js[:-1], axis=(1, 2)))))
    row["cut_balance"] = rc.cut_balance({t: rec[t] for t in rc.pow2_upto(T_RUN - 1) if t in rec},
                                        Js, indptr, indices, t0, labels=obs)
    for t1 in T1S:
        for jname, Jp in (("own", Js[t1]), ("mean", J)):
            for rule in ("minp", "sym"):
                row.update(rc.prediction_stats(rec[t1], Jp, indptr, indices, kap[t1] ** 2, obs, rule, f"{rule}_{jname}_t{t1}"))
    return row


def run_synthetic():
    from gnnlimit.core import kappa_estimate
    from experiments import exp_learned as el
    n = el.GK * (40 if SMOKE else el.GNB)
    kap = {t1: kappa_estimate(n + 2.0 + t1, T=10**6) for t1 in T1S}
    log(f"kappa(t0 + t1) = {kap}")
    rows = []
    cells = [(sh, 0.0, 0.0) for sh in SYN_SHIFTS] + [(sh, e, p) for sh in SYN_SHIFTS for e in SYN_ETAS if e > 0 for p in SYN_PS]
    for shift, eta, p in cells:
        for seed in SYN_SEEDS:
            rows.append(synthetic_task(eta, p, shift, seed, kap))
        last = rows[-len(SYN_SEEDS):]
        log(f"shift={shift:<4g} eta={eta:<5g} p={p:<4g}: n_obs {np.mean([r['n_obs'] for r in last]):5.1f}, unresolved "
            f"{np.mean([r['unresolved'] for r in last]):.3f}, ARI minp own t0/5/20 "
            + "/".join(f"{np.mean([r[f'minp_own_t{t}_ari'] for r in last]):.3f}" for t in T1S)
            + ", mean-score t20 " + f"{np.mean([r['minp_mean_t20_ari'] for r in last]):.3f}"
            + f", min eig J_s {min(r['Jsym_min_over_layers'] for r in last):.2f}"
            + f", cut-balance K all/in-cluster {np.mean([r['cut_balance']['max_all'] for r in last]):.1f}/"
            + f"{np.mean([r['cut_balance']['max_in'] for r in last]):.1f}, slopes vs log t "
            + f"{np.mean([r['cut_balance']['slope_all'] for r in last]):.2f}/{np.mean([r['cut_balance']['slope_in'] for r in last]):.2f}")
        rc.dump_json(OUT_SYN, dict(kappa=kap, meta=rc.run_meta(), rows=rows))


# ---------------------------------------------------------------------------------------------------------------
# B1: training
# ---------------------------------------------------------------------------------------------------------------
def train_task(args):
    exp, group, K, seed, alt, lam = args
    import torch
    torch.set_num_threads(1)
    from gnnlimit.models import Graph, fit_tuned
    A, X, y, tr, va, te = rc.make_task_data(exp, group, seed)
    r = fit_tuned(MODEL, K, X, y, tr, va, te, Graph(A), seed, alt=alt, opts=dict(lam=lam))
    st = r.pop("state", None)
    if st is not None:
        np.savez(state_path(exp, group, K, seed, alt, lam), **st)
    r.update(model=MODEL, lam=lam, depth=K, seed=seed, exp=exp, group=group, device="cpu", host=rc.run_meta()["host"], commit=rc.git_commit())
    return r


def run_train():
    os.makedirs(STATES, exist_ok=True)
    tasks = [(exp, g, K, s, alt, lam) for exp, g in groups() for K in DEPTHS for s in SEEDS for alt in (False, True)
             for lam in LAMS]
    rows = rc.load_json(OUT_TRAIN, [])
    done = {(r["exp"], r["group"], r["depth"], r["seed"], r["alt"], r["lam"]) for r in rows}
    tasks = [t for t in tasks if t not in done]
    tasks.sort(key=lambda t: t[2], reverse=True)  # deepest first
    log(f"train: {len(rows)} done, {len(tasks)} to run, commit {rc.git_commit()}")
    with Pool(int(os.environ.get("WORKERS", 3))) as pool:
        for i, row in enumerate(pool.imap_unordered(train_task, tasks)):
            rows.append(row)
            rc.dump_json(OUT_TRAIN, rows)
            log(f"{i + 1}/{len(tasks)} {row['exp']} {row['group']} K={row['depth']} s={row['seed']} alt={row['alt']} "
                f"lam={row['lam']:g}: val {row['val']:.3f} test {row['test']:.3f} c {row.get('c', float('nan')):.3g} "
                f"({row['seconds_total']:.0f}s)")


# ---------------------------------------------------------------------------------------------------------------
# B1: analysis of the trained networks
# ---------------------------------------------------------------------------------------------------------------
def drift_profile(Js):
    """delta_l = |J^(l+1) - J^(l)|_F / |J^(l)|_F, l = 0..K-2."""
    if len(Js) < 2:
        return []
    return [float(v) for v in np.linalg.norm(np.diff(Js, axis=0), axis=(1, 2)) / np.linalg.norm(Js[:-1], axis=(1, 2))]


def analyze_task(row, kap):
    from sklearn.metrics import adjusted_rand_score
    exp, group, K, seed, lam = row["exp"], row["group"], row["depth"], row["seed"], row["lam"]
    st = np.load(state_path(exp, group, K, seed, row["alt"], lam))
    A, X, y, tr, va, te = rc.make_task_data(exp, group, seed)
    indptr, indices = rc.csr_of(A)
    c, Js = float(st["c"]), st["J"]
    Z0 = st["z0"] / math.sqrt(c)
    t1s = sorted(set(T1S) | {K})
    ts = time.monotonic()
    ZT, rec, reached, norms = rc.run_dynamics(Z0, Js, indptr, indices, rc.T0_TRAINED, T_RUN,
                                              record=set(t1s) | {T_RUN // 2, T_RUN - 1} | rc.pow2_upto(T_RUN - 1))
    Zhalf = rec.get(T_RUN // 2, ZT)
    obs, obs_half, unres, scale = rc.observed(ZT, Zhalf, Z0, indptr, indices)
    last = Js[-1]
    sym_min = np.linalg.eigvalsh((Js + Js.transpose(0, 2, 1)) / 2)[:, 0]
    prof = drift_profile(Js)
    out = dict(exp=exp, group=group, depth=K, seed=seed, alt=row["alt"], lam=lam, test_reported=row["test"],
               val=row["val"], test_at_K=rc.readout_acc(rec[K], c, st, y, te) if K in rec else None,
               test_at_T=rc.readout_acc(ZT, c, st, y, te), reached=reached, n_obs=int(obs.max() + 1), unresolved=unres,
               stable=float(adjusted_rand_score(obs, obs_half)), ari_labels=float(adjusted_rand_score(y, obs)),
               last_step=float(np.abs(ZT - rec.get(T_RUN - 1, ZT)).max()), c=c,
               J_sym_min_layers=float(sym_min.min()), J_sym_min_last=float(sym_min[-1]),
               J_antisym_norm_last=float(np.linalg.norm((last - last.T) / 2, 2)),
               drift_profile=prof, drift_total=float(np.sum(prof)), drift_max=float(np.max(prof)) if prof else 0.0,
               max_abs_feature=norms)
    out["cut_balance"] = rc.cut_balance(
        {t: rec[t] for t in rc.pow2_upto(T_RUN - 1) if t in rec}, Js, indptr, indices, rc.T0_TRAINED, labels=obs)
    for t1 in t1s:
        Jown = Js[min(t1, K - 1)]
        out[f"dist_to_last_t{t1}"] = float(np.linalg.norm(Jown - last) / np.linalg.norm(last))
        for jname, Jp in (("own", Jown), ("last", last)):
            for rule in ("minp", "sym"):
                out.update(rc.prediction_stats(rec[t1], Jp, indptr, indices, kap[t1] ** 2, obs, rule, f"{rule}_{jname}_t{t1}"))
    out["seconds"] = time.monotonic() - ts
    return out


def run_analyze():
    from gnnlimit.core import kappa_estimate
    train_rows = rc.load_json(OUT_TRAIN, [])
    sel = rc.select_best(train_rows, key=lambda r: (r["exp"], r["group"], r["depth"], r["seed"], r["lam"]))
    sel = [r for r in sel if os.path.exists(state_path(r["exp"], r["group"], r["depth"], r["seed"], r["alt"], r["lam"]))]
    kap = {t1: kappa_estimate(rc.T0_TRAINED + t1, T=10**6) for t1 in sorted(set(T1S) | {r["depth"] for r in sel})}
    log(f"analyze: {len(sel)} selected networks; kappa(11 + t1) = {kap}")
    data = rc.load_json(OUT_TRAINED, dict(rows=[]))
    key = lambda r: (r["exp"], r["group"], r["depth"], r["seed"], r["lam"])
    done = {key(r) for r in data["rows"]}
    for r in sorted(sel, key=key):
        if key(r) in done:
            continue
        o = analyze_task(r, kap)
        data["rows"].append(o)
        data.update(kappa={str(k): v for k, v in kap.items()}, T=T_RUN, meta=rc.run_meta())
        rc.dump_json(OUT_TRAINED, data)
        K = o["depth"]
        log(f"{o['exp']} {o['group']:18s} K={K:3d} s={o['seed']} lam={o['lam']:<6g}: test {o['test_reported']:.3f} "
            f"(at K {o['test_at_K']:.3f}, at {T_RUN} {o['test_at_T']:.3f}), clusters {o['n_obs']}, unres {o['unresolved']:.2f}, "
            f"drift max {o['drift_max']:.3f}, ARI minp own t0/5/20/K "
            + "/".join(f"{o[f'minp_own_t{t}_ari']:.2f}" for t in sorted(set(T1S) | {K})))


# ---------------------------------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------------------------------
def run_summary():
    data = rc.load_json(OUT_TRAINED, dict(rows=[]))
    long = []
    for o in data["rows"]:
        for t1 in sorted(set(T1S) | {o["depth"]}):
            for jname in ("own", "last"):
                for rule in ("minp", "sym"):
                    p = f"{rule}_{jname}_t{t1}"
                    long.append(dict(experiment="B1", task=f"{o['exp']}:{o['group']}", variant=MODEL, lam=o["lam"],
                                     seed=o["seed"], alt=o["alt"], depth_K=o["depth"], depth_T=data.get("T"), t1=t1,
                                     score=jname, rule=rule, drift_total=o["drift_total"], drift_max=o["drift_max"],
                                     dist_to_last=o[f"dist_to_last_t{t1}"], J_sym_min_layers=o["J_sym_min_layers"],
                                     ari_pred_vs_T=o[f"{p}_ari"], false_persist=o[f"{p}_false_persist"],
                                     false_merge=o[f"{p}_false_merge"], n_clusters_pred=o[f"{p}_n"],
                                     n_clusters_T=o["n_obs"], unresolved=o["unresolved"], stable=o["stable"],
                                     acc_test_reported=o["test_reported"], acc_test_K=o["test_at_K"],
                                     acc_test_T=o["test_at_T"], cut_balance_max=o["cut_balance"]["max_all"],
                                     cut_balance_in_max=o["cut_balance"]["max_in"],
                                     cut_balance_slope=o["cut_balance"]["slope_all"],
                                     cut_balance_in_slope=o["cut_balance"]["slope_in"]))
    rc.write_csv(f"results/layerwise_summary{SFX}.csv", long)
    lines = ["# B1: layer-dependent scores", "",
             "Mean ARI of the directed rule (minp) against the partition after "
             f"{data.get('T')} layers; networks with unresolved < 0.05 only. 'own' = score of layer t1, 'last' = last trained layer.",
             "", "| lam | networks | drift max (median) | t1=0 own | t1=5 own | t1=20 own | t1=K own | t1=0 last | t1=20 last | acc K | acc T |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [o for o in data["rows"] if o["unresolved"] < 0.05]
    for lam in sorted({o["lam"] for o in rows}):
        g = [o for o in rows if o["lam"] == lam]
        m = lambda k: np.mean([o[k] for o in g])
        mk = np.mean([o[f"minp_own_t{o['depth']}_ari"] for o in g])
        lines.append(f"| {lam:g} | {len(g)} | {np.median([o['drift_max'] for o in g]):.3f} | {m('minp_own_t0_ari'):.3f} | "
                     f"{m('minp_own_t5_ari'):.3f} | {m('minp_own_t20_ari'):.3f} | {mk:.3f} | {m('minp_last_t0_ari'):.3f} | "
                     f"{m('minp_last_t20_ari'):.3f} | {m('test_at_K'):.3f} | {m('test_at_T'):.3f} |")
    tied = rc.load_json("results/learned_trained.json", dict(rows=[]))["rows"]
    tied = [o for o in tied if o["depth"] in DEPTHS and o["seed"] in SEEDS and o["unresolved"] < 0.05
            and (o["exp"], o["group"]) in set(groups())]
    if tied:
        m = lambda k: np.mean([o[k] for o in tied])
        lines.append(f"| tied (qk_cool) | {len(tied)} | 0 | {m('minp_ari_t0'):.3f} | {m('minp_ari_t5'):.3f} | "
                     f"{m('minp_ari_t20'):.3f} | -- | -- | -- | {m('test_at_K'):.3f} | {m('test_at_T'):.3f} |")
    open(f"results/layerwise_summary{SFX}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["synthetic"]:
        globals()[f"run_{mode}"]()
    log("done")
