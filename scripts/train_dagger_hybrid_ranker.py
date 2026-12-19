"""5-fold GroupKFold DAgger Expected-PQ + Backward-Pruning ranker over the hybrid pool (C1 U Seed2Curve).

Pools: built by scripts/build_hybrid_pool.py -> <dagger>/<pool>/{b11,dev280}/<wid>.pkl
  * train/tune strictly on b11 OOF (160 wells, disjoint from b11_eval80), evaluate on [b12-dev280-nested];
  * holdout135 is never read. Metric kernel: src/curve_pq.py (imported only).
Phases:  --phase oracle  : Oracle ceilings C1 / S2C / C1uS2C (+ C1_A1 in-harness anchor) on b11 and dev280
         --phase train   : DAgger (2 iters), tau tuning (1-param / 2-param, +- Backward Pruning), dev280 harness report
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.kaggle_phase4b_b11_dev280 as p4b  # noqa: E402
from scripts.build_hybrid_pool import INACT, SEED, DATA_ROOT, oracle_pq, pq_from_F  # noqa: E402
from scripts.train_c1_fusion import TEST_SHIFT_SCENARIOS  # noqa: E402
from scripts.train_denseflux_fusion_ranker import DEFAULT_B11_EXCLUDE  # noqa: E402
from scripts.train_phase5_fusion_ranker import _load_excluded_b11_wells, paired_bootstrap  # noqa: E402
from src.curve_pq import PAIR_F_MIN, WINDOW, _Parts, _parse_curves, _parse_zone, _prepare  # noqa: E402
from src.s2c_hybrid_pipeline import DYNAMIC_FEATURE_NAMES, compute_dynamic_features  # noqa: E402

DAGGER = Path("/mnt/e/rogii_cache/s2c_full_cache/dagger_v1")
EXTRA_NAMES = ["n_selected", "est_ngt", "est_ngt_minus_nsel", "c1_a1_selected", "len_frac"]
FEATURE_NAMES = DYNAMIC_FEATURE_NAMES + EXTRA_NAMES
C1_REF_REPORT = Path("/mnt/e/rogii_cache/df_fusion_v2/c1_fusion_report.json")
STOP_FLOOR = -0.03
MAX_STEPS = 30


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


# --------------------------------------------------------------------------- loading
def prep_pool(pool: dict[str, Any], keep_parts: bool) -> dict[str, Any]:
    for k, win in pool["wins"].items():
        win["F"] = np.asarray(win["F"], dtype=np.float32)
        for c in win["cands"]:
            xr = c.pop("x_u16")
            act = xr != INACT
            c["x_px"] = xr.astype(np.float32) / 8.0
            c["pres_prob"] = act.astype(np.uint8)
            c["n_act"] = int(act.sum())
            if not keep_parts:
                c.pop("parts", None)
        win["seeds_d"] = [{"seed_xy": (s[0], s[1]), "ann": s[2], "f1": s[3]} for s in win.get("seeds", [])]
    return pool


def load_pool(path: Path, keep_parts: bool = False) -> dict[str, Any]:
    return prep_pool(pickle.loads(path.read_bytes()), keep_parts)


def list_wids(pool_dir: Path, limit: int = 0) -> list[str]:
    w = sorted(p.stem for p in pool_dir.glob("*.pkl"))
    return w[:limit] if limit else w


# --------------------------------------------------------------------------- features / rollouts
def feat_matrix(win: dict[str, Any], S: list[int], idxs: list[int]) -> np.ndarray:
    pool = win["cands"]
    sel_objs = [pool[j] for j in S]
    en = float(win["est_ngt"])
    rows = []
    for i in idxs:
        c = pool[i]
        d = compute_dynamic_features(c, sel_objs, all_seeds=win["seeds_d"])
        ex = np.array([len(S), en, en - len(S), c["a1_sel"], c["n_act"] * 2.0 / WINDOW], dtype=np.float32)
        rows.append(np.concatenate([d, ex]))
    return np.stack(rows, axis=0) if rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)


def collect_dagger(wins: list[dict[str, Any]], predict: Callable | None, tau_roll: float = -0.01) -> tuple[np.ndarray, np.ndarray]:
    """Rollout (teacher = exact-gain greedy when predict is None, else the learned policy) + exact gain labels."""
    X_blocks, y_blocks = [], []
    for win in wins:
        n = len(win["cands"])
        n_g = win["n_gt"]
        if n == 0:
            continue
        F = win["F"]
        S: list[int] = []
        rem = list(range(n))
        cur = 0.0
        while rem and len(S) < MAX_STEPS:
            feats = feat_matrix(win, S, rem)
            gains = np.array([pq_from_F(F, S + [i], n_g) - cur for i in rem], dtype=np.float32)
            X_blocks.append(feats)
            y_blocks.append(gains)
            if predict is None:
                b = int(np.argmax(gains))
                if gains[b] <= 0.0:
                    break
            else:
                p = np.asarray(predict(feats), dtype=np.float64)
                b = int(np.argmax(p))
                if p[b] <= tau_roll:
                    break
            S.append(rem.pop(b))
            cur = pq_from_F(F, S, n_g)
    if not X_blocks:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.vstack(X_blocks), np.concatenate(y_blocks)


def fit_lgb(X: np.ndarray, y: np.ndarray, seed: int = 42):
    import lightgbm as lgb

    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, num_leaves=15, min_child_samples=60,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1)
    m.fit(X, y)
    return m


class Traj:
    """Greedy policy trajectory of one window (model preds of every pick) + lazily memoised leave-one-out preds."""

    def __init__(self, win: dict[str, Any], predict: Callable):
        self.win, self.predict = win, predict
        self.picks: list[int] = []
        self.preds: list[float] = []
        self.loo_cache: dict[tuple, np.ndarray] = {}
        n = len(win["cands"])
        rem = list(range(n))
        S: list[int] = []
        while rem and len(S) < MAX_STEPS:
            p = np.asarray(predict(feat_matrix(win, S, rem)), dtype=np.float64)
            b = int(np.argmax(p))
            if p[b] <= STOP_FLOOR:
                break
            self.picks.append(rem[b])
            self.preds.append(float(p[b]))
            S.append(rem.pop(b))

    def loo(self, S: list[int]) -> np.ndarray:
        key = tuple(S)
        v = self.loo_cache.get(key)
        if v is None:
            rows = []
            for m in range(len(S)):
                others = S[:m] + S[m + 1:]
                rows.append(feat_matrix(self.win, others, [S[m]])[0])
            v = np.asarray(self.predict(np.stack(rows, axis=0)), dtype=np.float64)
            self.loo_cache[key] = v
        return v

    def select(self, tau_fn: Callable[[int], float], bp: bool) -> list[int]:
        n = 0
        while n < len(self.picks) and self.preds[n] > tau_fn(n):
            n += 1
        S = self.picks[:n]
        if bp:
            while len(S) > 1:
                loo = self.loo(S)
                w = int(np.argmin(loo))
                if loo[w] < tau_fn(len(S) - 1):
                    S = S[:w] + S[w + 1:]
                else:
                    break
        return S


# --------------------------------------------------------------------------- aggregation
def win_record(win: dict[str, Any], S: list[int], wid: str, k: int) -> dict[str, Any]:
    n_g = win["n_gt"]
    F = win["F"]
    if not S:
        return {"wid": wid, "k": k, "n_gt": n_g, "pq": 0.0, "pairs": 0, "miss": n_g, "spur": 0, "mF": []}
    sub = F[S].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    ok = sub[r, c] >= PAIR_F_MIN
    pairs = int(ok.sum())
    val = float(sub[r, c][ok].sum() / (0.5 * (n_g + len(S))))
    return {"wid": wid, "k": k, "n_gt": n_g, "pq": val, "pairs": pairs, "miss": n_g - pairs, "spur": len(S) - pairs,
            "mF": [float(x) for x in sub[r, c][ok]]}


def aggregate(records: list[dict[str, Any]], meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """meta[wid] = {mode, W, s80, f200}. Per-well PQ = unweighted mean of its window PQs; overall = mean over wells."""
    by_w: dict[str, list[float]] = {}
    for r in records:
        by_w.setdefault(r["wid"], []).append(r["pq"])
    pw = {w: float(np.mean(v)) for w, v in by_w.items()}

    def mean_of(ws):
        v = [pw[w] for w in ws if w in pw]
        return round(float(np.mean(v)), 4) if v else None

    wids = list(pw)
    out: dict[str, Any] = {"n_wells": len(pw), "overall": mean_of(wids),
                           "s80": mean_of([w for w in wids if meta[w].get("s80")]),
                           "f200": mean_of([w for w in wids if meta[w].get("f200")])}
    by_mode: dict[str, list[str]] = {}
    for w in wids:
        by_mode.setdefault(meta[w]["mode"], []).append(w)
    out["by_mode"] = {m: {"n": len(v), "pq": mean_of(v)} for m, v in sorted(by_mode.items())}
    out["by_W"] = {"W<=1280": {"n": sum(meta[w]["W"] <= 1280 for w in wids), "pq": mean_of([w for w in wids if meta[w]["W"] <= 1280])},
                   "W>1280": {"n": sum(meta[w]["W"] > 1280 for w in wids), "pq": mean_of([w for w in wids if meta[w]["W"] > 1280])}}
    tw = {}
    all_sc = dict(TEST_SHIFT_SCENARIOS)
    all_sc["test_actual_1000"] = {"RGB": 0.569, "RGBA": 0.051, "P": 0.184, "1": 0.192, "L": 0.004}
    for sc, wts in all_sc.items():
        pt = ws = 0.0
        for m, wm in wts.items():
            v = [pw[w] for w in by_mode.get(m, [])]
            if v:
                pt += wm * float(np.mean(v))
                ws += wm
        tw[sc] = round(pt / max(1e-9, ws), 4)
    out["test_weighted"] = tw
    cr: dict[str, list[dict]] = {"gt_1_2": [], "gt_3_5": [], "gt_6p": []}
    for r in records:
        cr["gt_1_2" if r["n_gt"] <= 2 else ("gt_3_5" if r["n_gt"] <= 5 else "gt_6p")].append(r)
    out["by_crowding"] = {k: ({"n_win": len(v), "pq": round(float(np.mean([x["pq"] for x in v])), 4),
                                "miss_w": round(float(np.mean([x["miss"] for x in v])), 3),
                                "spur_w": round(float(np.mean([x["spur"] for x in v])), 3)} if v else {"n_win": 0})
                          for k, v in cr.items()}
    out["spur_per_win"] = round(float(np.mean([r["spur"] for r in records])), 3) if records else None
    out["miss_per_win"] = round(float(np.mean([r["miss"] for r in records])), 3) if records else None
    mf = [x for r in records for x in r["mF"]]
    out["mean_matched_F1"] = round(float(np.mean(mf)), 4) if mf else None
    out["per_well_pq"] = {w: round(v, 5) for w, v in pw.items()}
    return out


def geom_stats(win: dict[str, Any], S: list[int], Gw: list, zc: np.ndarray, acc: dict[str, float]) -> None:
    """Accumulate x-bias (signed, pred-gt) and share of 4..8px errors over points of matched pairs."""
    if not S or not Gw:
        return
    sub = win["F"][S].astype(np.float64)
    r, c = linear_sum_assignment(-sub)
    for a, b in zip(r, c):
        if sub[a, b] < PAIR_F_MIN:
            continue
        P = _prepare(win["cands"][S[a]]["parts"], zc)
        if P is None:
            continue
        d, idx = Gw[b].tree.query(P.pts, distance_upper_bound=8.0)
        m = np.isfinite(d)
        if not m.any():
            continue
        acc["n"] += float(m.sum())
        acc["dx"] += float((P.pts[m, 0] - Gw[b].pts[idx[m], 0]).sum())
        acc["n48"] += float(((d[m] > 4.0)).sum())


def finish_geom(acc: dict[str, float]) -> dict[str, Any]:
    n = max(1.0, acc["n"])
    return {"x_bias_px": round(acc["dx"] / n, 4), "err_4_8px_frac": round(acc["n48"] / n, 4)}


# --------------------------------------------------------------------------- metadata
def well_meta(split: str) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    if split == "dev280":
        b12 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b12.csv", dtype={"id": str})
        b12["Usage"] = "Public"
        s80, f200, dev, hold = p4b.split_b12_cohorts(b12, seed=SEED)
        assert set(dev["id"].astype(str)).isdisjoint(set(hold["id"].astype(str)))
        s80s, f200s = set(s80["id"].astype(str)), set(f200["id"].astype(str))
        meta = {str(w): {"s80": str(w) in s80s, "f200": str(w) in f200s} for w in dev["id"]}
        return dev, meta
    b11 = pd.read_csv(Path(DATA_ROOT) / "train_curves_b11.csv", dtype={"id": str})
    return b11, {str(w): {} for w in b11["id"]}


# --------------------------------------------------------------------------- ORACLE phase
def oracle_phase(pool_name: str, splits: list[str], limit: int) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for split in splits:
        pdir = DAGGER / pool_name / split
        if not pdir.is_dir():
            continue
        df, meta = well_meta(split)
        wids = list_wids(pdir, limit)
        if split == "b11":
            assert set(wids).isdisjoint(_load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)), "b11_eval80 leak"
        recs: dict[str, list] = {"C1": [], "S2C": [], "C1uS2C": [], "C1_A1_inharness": [], "n_cands_c1": [], "n_cands_s2c": []}
        for wid in wids:
            pool = load_pool(pdir / f"{wid}.pkl")
            meta[wid]["mode"], meta[wid]["W"] = pool["mode"], pool["W"]
            for k, win in pool["wins"].items():
                nc = len(win["cands"])
                src = np.array([c["src"] for c in win["cands"]], dtype=int)
                for name, mask in (("C1", src == 1), ("S2C", src == 0), ("C1uS2C", np.ones(nc, bool))):
                    ids = [int(i) for i in np.nonzero(mask)[0]]
                    pq, S = oracle_pq(win["F"], win["n_gt"], ids)
                    recs[name].append(win_record(win, S, wid, k))
                a1 = [i for i, c in enumerate(win["cands"]) if c["a1_sel"]]
                recs["C1_A1_inharness"].append(win_record(win, a1, wid, k))
                recs["n_cands_c1"].append(int((src == 1).sum()))
                recs["n_cands_s2c"].append(int((src == 0).sum()))
            del pool
        gc.collect()
        sub = {nm: aggregate(recs[nm], {w: meta[w] for w in wids if w in meta}) for nm in ("C1", "S2C", "C1uS2C", "C1_A1_inharness")}
        for nm in sub:
            sub[nm].pop("per_well_pq", None)
        sub["avg_cands_per_win"] = {"c1": round(float(np.mean(recs["n_cands_c1"])), 1), "s2c": round(float(np.mean(recs["n_cands_s2c"])), 1)}
        res[split] = sub
        print(f"[oracle:{pool_name}:{split}] n_wells={len(wids)} " + " ".join(f"{nm}={sub[nm]['overall']}" for nm in ("C1", "S2C", "C1uS2C", "C1_A1_inharness")), flush=True)
    return res


# --------------------------------------------------------------------------- TRAIN phase
def load_windows(pdir: Path, wids: list[str]) -> list[dict[str, Any]]:
    wins = []
    for wid in wids:
        pool = load_pool(pdir / f"{wid}.pkl")
        for k, win in sorted(pool["wins"].items()):
            win["wid"], win["k"], win["mode"], win["W"] = wid, int(k), pool["mode"], pool["W"]
            wins.append(win)
    return wins


def tau_grids() -> tuple[list[float], list[tuple[float, float]]]:
    g1 = [-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10]
    g2 = [(t0, t1) for t0 in (-0.02, -0.01, 0.0, 0.01, 0.02, 0.04) for t1 in (-0.02, 0.0, 0.02, 0.04, 0.08)]
    return g1, g2


def tune(trajs: list[Traj], wins: list[dict[str, Any]], bp: bool, mode: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Maximise exact b11-OOF PQ (unweighted over windows per well -> mean over wells)."""
    g1, g2 = tau_grids()
    pq_memo: dict[tuple, float] = {}
    results = []

    def run(tau_fn: Callable[[int], float]) -> float:
        by_w: dict[str, list[float]] = {}
        for tr, win in zip(trajs, wins):
            S = tr.select(tau_fn, bp)
            key = (win["wid"], win["k"], tuple(sorted(S)))
            v = pq_memo.get(key)
            if v is None:
                v = pq_from_F(win["F"], S, win["n_gt"])
                pq_memo[key] = v
            by_w.setdefault(win["wid"], []).append(v)
        return float(np.mean([np.mean(v) for v in by_w.values()]))

    if mode == "1p":
        for t in g1:
            results.append({"tau": t, "pq": run(lambda n, t=t: t)})
    else:
        for t0, t1 in g2:
            results.append({"tau0": t0, "tau1": t1, "pq": run(lambda n, t0=t0, t1=t1: t0 + t1 / (n + 1.0))})
    best = max(results, key=lambda r: r["pq"])
    return best, results


def train_phase(pool_name: str, limit: int, n_folds: int, tag: str) -> dict[str, Any]:
    from sklearn.model_selection import GroupKFold

    t_all = time.time()
    pdir_b = DAGGER / pool_name / "b11"
    b11_wids = list_wids(pdir_b, limit)
    assert set(b11_wids).isdisjoint(_load_excluded_b11_wells(DEFAULT_B11_EXCLUDE)), "b11_eval80 leak"
    wins = load_windows(pdir_b, b11_wids)
    print(f"b11: {len(b11_wids)} wells, {len(wins)} windows, rss peak {peak_gb():.2f} GB", flush=True)
    wid_arr = np.array([w["wid"] for w in wins])

    # iter 0 (oracle rollouts) per window, reused across folds
    t0 = time.time()
    d0: list[tuple[np.ndarray, np.ndarray]] = []
    for w in wins:
        d0.append(collect_dagger([w], None))
    print(f"DAgger iter0 oracle rollouts: {sum(len(y) for _, y in d0)} rows ({time.time()-t0:.0f}s)", flush=True)

    def stack(idx: list[int], d: list[tuple[np.ndarray, np.ndarray]]):
        xs = [d[i][0] for i in idx if len(d[i][1])]
        ys = [d[i][1] for i in idx if len(d[i][1])]
        return np.vstack(xs), np.concatenate(ys)

    gkf = GroupKFold(n_splits=min(n_folds, len(set(b11_wids))))
    trajs: list[Traj | None] = [None] * len(wins)
    fold_models = []
    for fi, (tr, va) in enumerate(gkf.split(wid_arr, groups=wid_arr)):
        t1 = time.time()
        X0, y0 = stack(list(tr), d0)
        m0 = fit_lgb(X0, y0, 42 + fi)
        d1 = {int(i): collect_dagger([wins[i]], m0.predict) for i in tr}
        X1, y1 = stack(list(tr), [d1.get(i, (np.zeros((0, len(FEATURE_NAMES))), np.zeros(0))) for i in range(len(wins))])
        m1 = fit_lgb(np.vstack([X0, X1]), np.concatenate([y0, y1]), 142 + fi)
        fold_models.append(m1)
        for i in va:
            trajs[int(i)] = Traj(wins[int(i)], m1.predict)
        print(f"  fold {fi}: iter0 rows={len(y0)} iter1 rows={len(y1)} oof-traj done ({time.time()-t1:.0f}s) peak {peak_gb():.2f} GB", flush=True)
        del d1, X0, y0, X1, y1
        gc.collect()

    # b11 OOF anchors
    def pq_of(sel_fn: Callable[[int], list[int]]) -> float:
        by_w: dict[str, list[float]] = {}
        for i, w in enumerate(wins):
            by_w.setdefault(w["wid"], []).append(pq_from_F(w["F"], sel_fn(i), w["n_gt"]))
        return float(np.mean([np.mean(v) for v in by_w.values()]))

    c1_a1_b11 = pq_of(lambda i: [j for j, c in enumerate(wins[i]["cands"]) if c["a1_sel"]])
    print(f"b11 in-harness C1_A1 anchor = {c1_a1_b11:.4f}", flush=True)
    tuning: dict[str, Any] = {"b11_C1_A1_inharness": round(c1_a1_b11, 4)}
    cfgs: dict[str, dict[str, Any]] = {}
    for bp in (True, False):
        for mode in ("1p", "2p"):
            best, allr = tune(trajs, wins, bp, mode)
            nm = f"{mode}_{'BP' if bp else 'noBP'}"
            tuning[nm] = {"best": best, "grid": allr}
            cfgs[nm] = {"mode": mode, "bp": bp, **best}
            print(f"  tune {nm}: best={best}", flush=True)

    # final model on all b11 (iter0 + iter1 rollouts of the full-data iter0 model)
    t1 = time.time()
    all_idx = list(range(len(wins)))
    X0, y0 = stack(all_idx, d0)
    m0 = fit_lgb(X0, y0, 7)
    d1 = [collect_dagger([w], m0.predict) for w in wins]
    X1, y1 = stack(all_idx, d1)
    final = fit_lgb(np.vstack([X0, X1]), np.concatenate([y0, y1]), 8)
    print(f"final model fitted ({time.time()-t1:.0f}s)", flush=True)
    imp = final.booster_.feature_importance(importance_type="gain")
    imp = imp / max(1e-9, imp.sum())
    top = sorted(zip(FEATURE_NAMES, imp.tolist()), key=lambda t: -t[1])
    feat_imp = [(n, round(v, 4)) for n, v in top[:12]]
    print("top-12 feature importances (gain share):", feat_imp, flush=True)
    del d0, d1, X0, y0, X1, y1, wins, trajs
    gc.collect()

    out_dir = DAGGER / f"out_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pickle.dump({"final": final, "fold_models": fold_models, "cfgs": cfgs, "features": FEATURE_NAMES},
                open(out_dir / "models.pkl.tmp", "wb"))
    os.replace(out_dir / "models.pkl.tmp", out_dir / "models.pkl")

    report = {"pool": pool_name, "b11_wells": len(b11_wids), "tuning": tuning, "cfgs": cfgs, "top12_importance": feat_imp,
              "dev280": evaluate_dev280(pool_name, final, cfgs, limit), "peak_rss_gb": round(peak_gb(), 2),
              "minutes": round((time.time() - t_all) / 60.0, 1)}
    (out_dir / "report.json.tmp").write_text(json.dumps(report, indent=1))
    os.replace(out_dir / "report.json.tmp", out_dir / "report.json")
    return report


def evaluate_dev280(pool_name: str, model: Any, cfgs: dict[str, dict[str, Any]], limit: int) -> dict[str, Any]:
    pdir = DAGGER / pool_name / "dev280"
    dev, meta = well_meta("dev280")
    rows = {str(r.id): r for r in dev.itertuples(index=False)}
    wids = list_wids(pdir, limit)
    names = ["C1_A1_inharness"] + list(cfgs.keys()) + ["ORACLE_C1", "ORACLE_S2C", "ORACLE_C1uS2C"]
    recs: dict[str, list] = {n: [] for n in names}
    geo = {n: {"n": 0.0, "dx": 0.0, "n48": 0.0} for n in names}
    t0 = time.time()
    for wi, wid in enumerate(wids):
        pool = load_pool(pdir / f"{wid}.pkl", keep_parts=True)
        meta[wid]["mode"], meta[wid]["W"] = pool["mode"], pool["W"]
        r = rows[wid]
        zone = _parse_zone(r.zone)
        Gall = _Parts(_parse_curves(r.curves, ValueError, wid))
        for k, win in sorted(pool["wins"].items()):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], win["y0"])
            zc[:, 3] = np.minimum(zc[:, 3], win["y1"])
            zc = zc[zc[:, 3] > zc[:, 1]]
            Gw = Gall.window(zc)
            tr = Traj(win, model.predict)
            sels = {"C1_A1_inharness": [j for j, c in enumerate(win["cands"]) if c["a1_sel"]]}
            for nm, cf in cfgs.items():
                if cf["mode"] == "1p":
                    fn = lambda n, t=cf["tau"]: t  # noqa: E731
                else:
                    fn = lambda n, a=cf["tau0"], b=cf["tau1"]: a + b / (n + 1.0)  # noqa: E731
                sels[nm] = tr.select(fn, cf["bp"])
            src = np.array([c["src"] for c in win["cands"]], dtype=int)
            for nm, mask in (("ORACLE_C1", src == 1), ("ORACLE_S2C", src == 0), ("ORACLE_C1uS2C", np.ones(len(src), bool))):
                sels[nm] = oracle_pq(win["F"], win["n_gt"], [int(i) for i in np.nonzero(mask)[0]])[1]
            for nm, S in sels.items():
                recs[nm].append(win_record(win, S, wid, int(k)))
                geom_stats(win, S, Gw, zc, geo[nm])
        del pool
        if (wi + 1) % 40 == 0:
            print(f"  dev280 eval {wi+1}/{len(wids)} ({time.time()-t0:.0f}s) peak {peak_gb():.2f} GB", flush=True)
    ref = json.loads(C1_REF_REPORT.read_text())["stages"]["C1_A1_S4_UpgradedRanker"]["per_well_pq"]
    ref = {str(k): float(v) for k, v in ref.items()}
    out: dict[str, Any] = {}
    for nm in names:
        ag = aggregate(recs[nm], meta)
        ag.update(finish_geom(geo[nm]))
        pw = ag.pop("per_well_pq")
        ag["vs_C1_A1_0.8069_bootstrap"] = paired_bootstrap(ref, {w: float(v) for w, v in pw.items()}, wids, seed=SEED)
        out[nm] = ag
        print(f"[dev280] {nm:18s} overall={ag['overall']} s80={ag['s80']} f200={ag['f200']} spur={ag['spur_per_win']} miss={ag['miss_per_win']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["oracle", "train"], required=True)
    ap.add_argument("--pool", default="pool_old")
    ap.add_argument("--limit", type=int, default=0, help="limit #wells per split (smoke test)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.phase == "oracle":
        res = oracle_phase(a.pool, ["b11", "dev280"], a.limit)
        p = DAGGER / f"oracle_{a.pool}{a.tag}.json"
        p.write_text(json.dumps(res, indent=1))
        print(f"saved {p}; peak RSS {peak_gb():.2f} GB", flush=True)
    else:
        train_phase(a.pool, a.limit, a.folds, a.tag or a.pool)
        print(f"done; peak RSS {peak_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
