#!/usr/bin/env python3
"""FAR-budgeted early-warning evaluation for the XMEAS10 / IDV13 mag-25 study (v2 protocol).

Protocol (see paper Sec. 3.3 / 4.2, revised):
  * confirmed alarm  : the plant limit must be violated for `on_delay` consecutive samples
                       (ISA-18.2 / EEMUA-191 on-delay; suppresses fleeting / chattering alarms)
  * decision         : a window alarms when any of the H forecast steps leaves the band by
                       more than a margin delta >= 0, i.e. max_h max(yhat-u, l-yhat) > delta.
  * FAR budget       : delta is the smallest margin whose pre-onset false-prognosis rate on the
                       CALIBRATION split (healthy windows of runs never used for training or
                       testing) is <= beta, via the split-conformal order statistic. delta is never
                       negative: the plant limit is never relaxed.  Same rule for every method.
  * positives        : clean windows (C in-band samples before the origin) whose H-step
                       horizon contains a confirmed-alarm sample.
  * FAR (Eq. 17)     : alarms on clean windows lying entirely before the first confirmed
                       onset of their run, over all such windows (nuisance rate in normal operation).
  * lead time        : over the onsets the method anticipates, earliest alarming clean origin.

Usage:
  python scripts/prognosis_budget_eval.py --config setting/bm_budget_v2.yaml
  python scripts/prognosis_budget_eval.py --config ... --on-delay 1 --budget 0.005 --delta0
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.batch_metrics import build_window_starts, contiguous_events  # noqa: E402

RATIOS = ["r0p01", "r0p05", "r0p1", "r0p25", "r0p5", "r1p0"]
PCT = dict(zip(RATIOS, ["1%", "5%", "10%", "25%", "50%", "100%"]))
ORDER = ["union", "union3", "unionFM", "unionFM2", "diff", "raw", "diff2", "Time-MoE", "Sundial",
         "STAConvBiLSTM", "TCNTransformer", "DiPCALSTM", "CNNLSTM", "LSTMGRU"]


def confirm(oob: np.ndarray, k: int) -> np.ndarray:
    """On-delay: a sample is a confirmed alarm when it is the k-th consecutive out-of-band sample."""
    if k <= 1:
        return oob.copy()
    out = np.zeros_like(oob); run = 0
    for i, a in enumerate(oob):
        run = run + 1 if a else 0
        if run >= k:
            out[i] = True
    return out


class Split:
    """Ground truth + window bookkeeping for one list of run CSVs."""

    def __init__(self, files, p, H, C, k, clean_on="raw"):
        self.H, self.C = H, C
        series, flen = [], []
        for name in files:
            arr = pd.read_csv(Path(p["data_root"]) / name)[p["target"]].to_numpy(copy=True)
            series.append(arr); flen.append(len(arr))
        self.series = np.concatenate(series); self.flen = flen
        self.off = np.cumsum([0] + flen)
        self.oob = (self.series > p["high"]) | (self.series < p["low"])
        self.alarm = confirm(self.oob, k)
        self.events = contiguous_events(self.alarm)
        ws, fidx = build_window_starts(int(p["seq_len"]), int(p["pred_len"]), flen)
        self.ws, self.fidx = np.asarray(ws), np.asarray(fidx)
        al = self.alarm
        # clean filter: the measured target must be strictly inside the band for the C samples
        # before the origin (clean_on="raw"); "confirmed" would let not-yet-confirmed excursions
        # through and credit trivial alarms anchored on an already-out-of-band last sample.
        cl_src = self.oob if clean_on == "raw" else al
        self.clean = np.array([not cl_src[max(0, s - C):s].any() for s in self.ws])
        self.true_alarm = np.array([al[s:s + H].any() for s in self.ws])
        self.pos = self.true_alarm & self.clean
        self.neg_all = (~self.true_alarm) & self.clean
        first = []
        for f in range(len(flen)):
            seg = al[self.off[f]:self.off[f + 1]]
            first.append(self.off[f] + (int(np.argmax(seg)) if seg.any() else len(seg)))
        self.first_onset = np.array(first)
        self.neg_pre = self.clean & (self.ws + H - 1 < self.first_onset[self.fidx])
        self.reachable = [st for st, _ in self.events
                          if np.any(self.clean & (self.ws <= st) & (st <= self.ws + H - 1))]
        self.true_H = np.stack([self.series[s:s + H] for s in self.ws])

    def describe(self):
        return (f"runs={len(self.flen)} windows={len(self.ws)} clean={int(self.clean.sum())} "
                f"positives={int(self.pos.sum())} pre-onset negatives={int(self.neg_pre.sum())} "
                f"all clean negatives={int(self.neg_all.sum())} confirmed onsets={len(self.events)} "
                f"reachable={len(self.reachable)} first-onset rows={self.first_onset - self.off[:-1]}")


def load_pred(d: Path, H: int) -> np.ndarray:
    pr = np.load(d / "pred.npy")
    pr = pr[:, :, -1] if pr.ndim == 3 else pr
    return pr[:, :H].astype(np.float64)


def exceedance(pred, high, low, mode="any"):
    """Per-window exceedance score over the H horizon steps (positive = beyond the band)."""
    e = np.maximum(pred - high, low - pred)
    if mode == "any":
        return e.max(axis=1)
    if mode == "2of":                       # second-largest step exceedance: >=2 steps beyond
        return np.sort(e, axis=1)[:, -2]
    if mode == "mean":
        return e.mean(axis=1)
    if mode == "last":
        return e[:, -1]
    raise ValueError(mode)


def calibrate(score_cal, beta):
    """Split-conformal margin: smallest delta>=0 with P(score>delta) <= beta on the calibration set."""
    s = np.sort(score_cal); n = len(s)
    q = int(np.ceil((n + 1) * (1 - beta)))
    delta = s[min(q, n) - 1] if q <= n else np.inf
    return float(max(0.0, delta))


def allocate(sc_members, sp_cal: Split, beta, budget_grid=None, safety=1.0):
    """Per-member margins (delta_v >= 0) chosen on the CALIBRATION split only: enumerate per-member
    budget levels, keep allocations whose union pre-onset FAR on calibration is <= safety*beta, and
    return the one with the highest calibration recall (ties: longer lead, then smaller margins)."""
    import itertools
    K = len(sc_members)
    if K == 1:
        return [calibrate(sc_members[0][sp_cal.neg_pre], safety * beta)]
    n_lev = {2: 11, 3: 8}.get(K, 6)                 # coarser grid for larger pools (n_lev^K combos)
    grid = budget_grid if budget_grid is not None else np.linspace(0, beta, n_lev)
    cands = [[calibrate(sc[sp_cal.neg_pre], b) if b > 0 else float(sc[sp_cal.neg_pre].max()) + 1e-9
              for b in grid] for sc in sc_members]
    best, best_key = None, None
    for combo in itertools.product(*cands):
        alarm = np.any([sc > d for sc, d in zip(sc_members, combo)], axis=0)
        far = float(alarm[sp_cal.neg_pre].mean())
        if far > safety * beta + 1e-12:
            continue
        rec = float(alarm[sp_cal.pos].mean())
        leads = []
        for st, _ in sp_cal.events:
            cand = np.where(alarm & sp_cal.clean & (sp_cal.ws <= st) & (st <= sp_cal.ws + sp_cal.H - 1))[0]
            if cand.size:
                leads.append(max(1, min(st - int(sp_cal.ws[cand].min()) + 1, sp_cal.H)))
        key = (rec, float(np.mean(leads)) if leads else 0.0, -float(np.sum(combo)))
        if best_key is None or key > best_key:
            best, best_key = list(combo), key
    return best


def score_metrics(alarm, sp: Split, step_min):
    rec = float(alarm[sp.pos].mean()) if sp.pos.any() else np.nan
    far = float(alarm[sp.neg_pre].mean()) if sp.neg_pre.any() else np.nan
    far_all = float(alarm[sp.neg_all].mean()) if sp.neg_all.any() else np.nan
    leads, first_leads = [], []
    first_set = set(int(x) for x in sp.first_onset)
    for st, _ in sp.events:
        cand = np.where(alarm & sp.clean & (sp.ws <= st) & (st <= sp.ws + sp.H - 1))[0]
        if cand.size == 0:
            continue
        ld = max(1, min(st - int(sp.ws[cand].min()) + 1, sp.H))
        leads.append(ld)
        if st in first_set:
            first_leads.append(ld)
    return dict(recall=rec, FAR=far, FAR_allclean=far_all,
                lead_min=float(np.mean(leads)) * step_min if leads else np.nan,
                n_events_anticipated=len(leads), n_events_reachable=len(sp.reachable),
                first_onsets_anticipated=len(first_leads), n_runs=len(sp.flen),
                first_onset_lead_min=float(np.mean(first_leads)) * step_min if first_leads else np.nan)


def union_envelope(preds, high, low, base=-1):
    P = np.stack(preds, 0); hi, lo = P.max(0), P.min(0)
    out = preds[base].copy()
    out = np.where(hi > high, hi, out)
    return np.where(lo < low, lo, out)


def run(cfg, on_delay=None, budget=None, delta0=False, H=None, C=None, verbose=True, clean_on="raw",
        score="any", alloc="common", safety=1.0):
    p = dict(cfg["params"])
    lim = pd.read_csv(p["limit_csv_path"], index_col=0)
    p["high"] = float(lim.loc[p["target"]].iloc[1]); p["low"] = float(lim.loc[p["target"]].iloc[2])
    H = int(H or p["eval_steps"]); C = int(C or p["input_clean_steps"])
    k = int(on_delay if on_delay is not None else p.get("on_delay", 3))
    beta = float(budget if budget is not None else p.get("budget", 0.01))
    step = float(p.get("step_min", 3.0))
    results_root = ROOT / p.get("results_root", "results")
    cal = Split(cfg["cal"], p, H, C, k, clean_on); test = Split(cfg["test"], p, H, C, k, clean_on)
    if verbose:
        print(f"target={p['target']} band=({p['low']:.6f},{p['high']:.6f}) H={H} C={C} on_delay={k} budget={beta} delta0={delta0} clean_on={clean_on}")
        print("CAL :", cal.describe()); print("TEST:", test.describe())
    rows = []
    for m in cfg["methods"]:
        mdl, rt = m["name"].split("||")
        members = m["members"]
        try:
            pc = [load_pred(results_root / f"{d}_cal25", H) for d in members]
            pt = [load_pred(results_root / f"{d}_test12", H) for d in members]
        except FileNotFoundError as e:
            print("MISSING", m["name"], e, file=sys.stderr); continue
        scs = [exceedance(x, p["high"], p["low"], score) for x in pc]
        sts = [exceedance(x, p["high"], p["low"], score) for x in pt]
        if delta0:
            deltas = [0.0] * len(scs)
        elif alloc == "search":
            deltas = allocate(scs, cal, beta, safety=safety)
        else:                                   # one common margin on the union score
            d = calibrate(np.max(scs, 0)[cal.neg_pre], safety * beta); deltas = [d] * len(scs)
        alarm_t = np.any([x > d for x, d in zip(sts, deltas)], axis=0)
        alarm_c = np.any([x > d for x, d in zip(scs, deltas)], axis=0)
        delta = float(np.max(deltas)) if len(set(deltas)) == 1 else float("nan")
        met = score_metrics(alarm_t, test, step)
        met_cal = float(alarm_c[cal.neg_pre].mean())
        env = union_envelope(pt, p["high"], p["low"]) if len(pt) > 1 else pt[0]
        mse = float(((env - test.true_H) ** 2).mean()) * 1e3
        rows.append(dict(mdl=mdl, rt=rt, delta=delta, deltas=json.dumps([round(d, 5) for d in deltas]),
                         FAR_cal=met_cal, MSE_H_x1e3=mse, **met))
    return pd.DataFrame(rows), dict(H=H, C=C, on_delay=k, budget=beta, cal=cal, test=test)


def show(df):
    pd.set_option("display.width", 250)
    for metric, nd in [("recall", 3), ("FAR", 4), ("lead_min", 2), ("delta", 4), ("MSE_H_x1e3", 3),
                       ("FAR_allclean", 4), ("first_onsets_anticipated", 0), ("first_onset_lead_min", 2)]:
        piv = df.pivot_table(index="mdl", columns="rt", values=metric)
        piv = piv.reindex(index=[m for m in ORDER if m in piv.index], columns=[c for c in RATIOS if c in piv.columns])
        piv.columns = [PCT[c] for c in piv.columns]
        print(f"\n=== {metric} ===\n{piv.round(nd).to_string()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "setting/bm_budget_v2.yaml"))
    ap.add_argument("--on-delay", type=int, default=None); ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--H", type=int, default=None); ap.add_argument("--C", type=int, default=None)
    ap.add_argument("--delta0", action="store_true", help="no margin: alarm at the plant limit itself")
    ap.add_argument("--clean-on", default="raw", choices=["raw", "confirmed"],
                    help="pre-origin clean filter tested on the raw out-of-band series (default) or on the confirmed alarm")
    ap.add_argument("--score", default="any", choices=["any", "2of", "mean", "last"])
    ap.add_argument("--alloc", default="search", choices=["common", "search"],
                    help="union margin: one common delta, or per-member deltas searched on the calibration split")
    ap.add_argument("--safety", type=float, default=0.8, help="search allocations against safety*budget (guards the selection bias of the search)")
    ap.add_argument("--out", default=None); ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    df, info = run(cfg, a.on_delay, a.budget, a.delta0, a.H, a.C, verbose=not a.quiet, clean_on=a.clean_on,
                   score=a.score, alloc=a.alloc, safety=a.safety)
    show(df)
    out = Path(a.out) if a.out else ROOT / f"results/XMEAS10_budget_v2_k{info['on_delay']}_b{info['budget']}{'_delta0' if a.delta0 else ''}{'' if a.clean_on == 'raw' else '_cleanconf'}_{a.score}_{a.alloc}_s{a.safety}_C{info['C']}.csv"
    df.to_csv(out, index=False); print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
