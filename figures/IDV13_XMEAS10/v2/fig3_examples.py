"""Fig. 2(b) trajectory panel and Fig. 3 example windows for the v2 protocol.

Everything is computed from the frozen forecasts in results/x10_*_test12 and the margins in
results/budget_v2/main.csv, with the SAME ground truth (confirmed alarms, clean filter) as
scripts/prognosis_budget_eval.py, so the windows shown are exactly the ones the tables score.
"""
import json, sys
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import yaml
from scripts import prognosis_budget_eval as pbe
from figures.IDV13_XMEAS10.v2.plot_v2_figures import STYLE, IKB, INK, GREY_DARK, GREY_LIGHT, PAPER, FS

CFG = yaml.safe_load((ROOT / "setting/bm_budget_v2.yaml").read_text())
P = dict(CFG["params"]); _lim = pd.read_csv(P["limit_csv_path"], index_col=0)
P["high"] = float(_lim.loc[P["target"]].iloc[1]); P["low"] = float(_lim.loc[P["target"]].iloc[2])
H, C, K, STEP = int(P["eval_steps"]), int(P["input_clean_steps"]), int(P.get("on_delay", 3)), float(P.get("step_min", 3.0))
TEST_RUNS = [int(n.split("Run")[-1].split(".")[0]) for n in CFG["test"]]
MAIN = pd.read_csv(ROOT / "results/budget_v2/main.csv")
DL = ["STAConvBiLSTM", "TCNTransformer", "DiPCALSTM", "CNNLSTM", "LSTMGRU"]
DL_LABEL = {"STAConvBiLSTM": "STA-ConvBiLSTM", "TCNTransformer": "TCN-Transformer", "DiPCALSTM": "DiPCA-LSTM",
            "CNNLSTM": "CNN-LSTM", "LSTMGRU": "LSTM-GRU"}


def test_split():
    return pbe.Split(CFG["test"], P, H, C, K, clean_on="raw")


def load_methods(rt="r0p01"):
    """Forecasts (first H steps, raw units) and calibrated margins of every method at ratio rt."""
    R = ROOT / "results"
    dirs = {"raw": f"x10_raw_{rt}_test12", "diff": f"x10_diff_{rt}_test12", "diff2": f"x10_diff2_{rt}_test12",
            "Time-MoE": "x10_timemoe_test12", "Sundial": "x10_sundial_test12", **{m: f"x10_{m}_{rt}_test12" for m in DL}}
    F = {k: pbe.load_pred(R / d, H) for k, d in dirs.items()}
    def deltas(m): return json.loads(MAIN[(MAIN.mdl == m) & (MAIN.rt == rt)].deltas.iloc[0])
    d_union = deltas("union")                       # [delta_raw, delta_diff] of the budgeted union
    D = {"raw": d_union[0], "diff": d_union[1], "diff2": deltas("diff2")[0],
         "Time-MoE": deltas("Time-MoE")[0], "Sundial": deltas("Sundial")[0], **{m: deltas(m)[0] for m in DL}}
    return F, D


def alarms(F, D):
    return {k: pbe.exceedance(F[k], P["high"], P["low"]) > D[k] for k in F}


def pick_examples(sp, F, D):
    """(a): velocity view alarms, level view + every baseline silent; (b): level view alarms, velocity + baselines silent.
    Among candidates prefer onsets deep in the horizon (longer lead) and the largest guarded exceedance."""
    A = alarms(F, D); others = ["diff2", "Time-MoE", "Sundial"] + DL
    silent = ~np.any([A[m] for m in others], axis=0)
    ex = {k: pbe.exceedance(F[k], P["high"], P["low"]) for k in ("raw", "diff")}
    onset_step = np.array([int(np.argmax(sp.alarm[s:s + H])) + 1 if sp.alarm[s:s + H].any() else 0 for s in sp.ws])
    def best(mask, key):
        idx = np.where(mask)[0]
        if idx.size == 0: return None
        score = (onset_step[idx] >= 3) * 10 + (ex[key][idx] - D[key])
        return int(idx[np.argmax(score)])
    a = best(sp.pos & A["diff"] & ~A["raw"] & silent, "diff")
    b = best(sp.pos & A["raw"] & ~A["diff"] & silent, "raw")
    return {"a": a, "b": b}


def _run_origin(sp, gi):
    f = int(sp.fidx[gi]); return TEST_RUNS[f], int(sp.ws[gi] - sp.off[f])


def fig3(rt="r0p01", gis=None, ctx=20, show=False):
    sp = test_split(); F, D = load_methods(rt)
    gis = gis or pick_examples(sp, F, D)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6)); fig.patch.set_facecolor(PAPER)
    handles = {}
    for ax, (tag, gi) in zip(axes, gis.items()):
        s0 = int(sp.ws[gi]); run, local = _run_origin(sp, gi)
        tctx = np.arange(-ctx + 1, 1) * STEP; tf = np.arange(1, H + 1) * STEP
        ctx_y = sp.series[s0 - ctx:s0]; truth = sp.series[s0:s0 + H]; anchor = ctx_y[-1]
        ax.axhspan(P["low"], P["high"], color="#2e8b57", alpha=0.07, zorder=0)
        for yv, nm in ((P["high"], "u"), (P["low"], "ℓ")):
            ax.axhline(yv, color="#a03a2e", lw=1.0, ls=(0, (6, 3)), zorder=2)
            ax.text(tctx[0], yv, f" {nm}", color="#a03a2e", fontsize=9, va="bottom", ha="left")
        for key, lab in (("diff", r"$u+\delta_{\nabla}$"), ("raw", r"$u+\delta_{raw}$")):
            if D[key] > 0:
                ax.axhline(P["high"] + D[key], color=STYLE[key][1], lw=0.9, ls=(0, (2, 2)), zorder=2)
                ax.text(tf[-1], P["high"] + D[key], lab + " ", color=STYLE[key][1], fontsize=8.5, va="bottom", ha="right")
        ax.axvline(0, color=GREY_LIGHT, lw=0.9, zorder=1)
        # union envelope of the two guarded members
        lo = np.minimum(F["raw"][gi], F["diff"][gi]); hi = np.maximum(F["raw"][gi], F["diff"][gi])
        ax.fill_between(np.r_[0, tf], np.r_[anchor, lo], np.r_[anchor, hi], color=IKB, alpha=0.10, zorder=2)
        # the proposed decision: union trajectory (Eq. 20 envelope, same object scored in Table 5) + the step at which it alarms
        uni = pbe.union_envelope([F["raw"][gi:gi + 1], F["diff"][gi:gi + 1]], P["high"], P["low"])[0]
        a_raw = (F["raw"][gi] > P["high"] + D["raw"]) | (F["raw"][gi] < P["low"] - D["raw"])
        a_dif = (F["diff"][gi] > P["high"] + D["diff"]) | (F["diff"][gi] < P["low"] - D["diff"])
        fire = np.where(a_raw | a_dif)[0]
        for key in DL:
            handles[key], = ax.plot(np.r_[0, tf], np.r_[anchor, F[key][gi]], color="#9aa6ad", lw=1.0, ls=(0, (1, 1.2)), zorder=3,
                                    label=DL_LABEL[key])
        for key in ("Time-MoE", "Sundial"):
            handles[key], = ax.plot(np.r_[0, tf], np.r_[anchor, F[key][gi]], color=STYLE[key][1], lw=1.2, ls=(0, (5, 2)), zorder=4,
                                    label=STYLE[key][0])
        handles["diff2"], = ax.plot(np.r_[0, tf], np.r_[anchor, F["diff2"][gi]], color=STYLE["diff2"][1], lw=1.3, ls="-", marker="^",
                                    ms=4, mfc=PAPER, zorder=5, label=STYLE["diff2"][0])
        handles["raw"], = ax.plot(np.r_[0, tf], np.r_[anchor, F["raw"][gi]], color=STYLE["raw"][1], lw=2.0, marker="s", ms=4.5,
                                  mfc=PAPER, zorder=6, label=STYLE["raw"][0])
        handles["diff"], = ax.plot(np.r_[0, tf], np.r_[anchor, F["diff"][gi]], color=STYLE["diff"][1], lw=2.0, marker="o", ms=4.5,
                                   mfc=PAPER, zorder=6, label=STYLE["diff"][0])
        handles["truth"], = ax.plot(np.r_[tctx, tf], np.r_[ctx_y, truth], color=INK, lw=1.8, marker="o", ms=3.4, zorder=7, label="measured XMEAS10")
        handles["union"], = ax.plot(np.r_[0, tf], np.r_[anchor, uni], color=IKB, lw=2.8, marker="*", ms=11, mec="white", mew=0.6,
                                    zorder=8, label=r"Budgeted union (raw $\vee$ $\nabla$), proposed")
        if fire.size:
            k1 = int(fire[0])
            ax.annotate(f"union alarm issued at the origin:\nguarded crossing predicted at +{int(tf[k1])} min",
                        (tf[k1], uni[k1]), xytext=(0.03, 0.96), textcoords="axes fraction", fontsize=8.8, color=IKB,
                        ha="left", va="top", bbox=dict(boxstyle="round,pad=0.3", fc=PAPER, ec=IKB, lw=0.8),
                        arrowprops=dict(arrowstyle="->", color=IKB, lw=1.0, shrinkB=6))
        on = np.where(sp.alarm[s0:s0 + H])[0]
        if on.size:
            k0 = int(on[0]); ax.scatter(tf[k0], truth[k0], s=240, marker="*", c=IKB, edgecolor="white", lw=0.8, zorder=9)
            ax.annotate(r"confirmed onset $\tau^{*}$", (tf[k0], truth[k0]), xytext=(-14, -28), textcoords="offset points",
                        fontsize=9, color=IKB, ha="right", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc=PAPER, ec="none", alpha=0.85),
                        arrowprops=dict(arrowstyle="-", color=IKB, lw=0.8))
        catcher = r"velocity view ($\nabla$) alarms; level view and every baseline silent" if tag == "a" else \
                  "level view (raw) alarms; velocity view and every baseline silent"
        ax.set_title(f"({tag})  Run {run}, origin t = {local * STEP / 60:.2f} h, ρ = {rt[1:].replace('p', '.')}: {catcher}",
                     fontsize=8.8, color=INK, loc="left", pad=8)
        ax.set_xlabel("time from forecast origin (min)", fontsize=FS["label"], color=INK)
        ax.set_xlim(tctx[0] - 1, tf[-1] + 1); ax.tick_params(labelsize=FS["tick"])
    axes[0].set_ylabel("XMEAS10 purge rate", fontsize=FS["label"], color=INK)
    order = ["truth", "union", "diff", "raw", "diff2", "Time-MoE", "Sundial"] + DL
    fig.legend([handles[k] for k in order], [handles[k].get_label() for k in order], loc="lower center", ncol=6,
               fontsize=7.6, frameon=True, framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(OUT / f"fig3_example_windows.{ext}", dpi=300, bbox_inches="tight")
    print("saved", OUT / "fig3_example_windows.png", "windows:", gis, {t: _run_origin(sp, g) for t, g in gis.items()})
    return fig


def fig2b(run=10, show=False):
    """Representative IDV13 (mag 25) trajectory of XMEAS10 with the (ℓ, u) band, the raw excursions and the first confirmed onset."""
    sp = test_split(); f = TEST_RUNS.index(run); s = sp.series[sp.off[f]:sp.off[f + 1]]; a = sp.alarm[sp.off[f]:sp.off[f + 1]]
    t = np.arange(len(s)) * STEP / 60
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); fig.patch.set_facecolor(PAPER)
    ax.axhspan(P["low"], P["high"], color="#2e8b57", alpha=0.08, zorder=0)
    for yv, nm in ((P["high"], "u"), (P["low"], "ℓ")):
        ax.axhline(yv, color="#a03a2e", lw=1.0, ls=(0, (6, 3)), zorder=2); ax.text(t[-1], yv, f"{nm} ", color="#a03a2e", fontsize=9.5, va="bottom", ha="right")
    ax.plot(t, s, color=INK, lw=0.9, zorder=4, label="XMEAS10 purge rate")
    ax.fill_between(t, s.min(), s.max(), where=a, color=IKB, alpha=0.10, zorder=1, label="confirmed alarm (k = 3)")
    first = int(np.argmax(a)) if a.any() else None
    if first is not None:
        ax.axvline(t[first], color=IKB, lw=1.4, ls=(0, (3, 2)), zorder=5)
        ax.text(t[first], s.max(), r"  first confirmed onset $\tau^{*}$", color=IKB, fontsize=9, va="top", ha="left", fontweight="bold")
        ax.annotate("", xy=(t[first], s.min()), xytext=(t[0], s.min()), arrowprops=dict(arrowstyle="<->", color=GREY_DARK, lw=0.9))
        ax.text(t[first] / 2, s.min(), "normal operation: FAR denominator", color=GREY_DARK, fontsize=8.5, ha="center", va="bottom")
    ax.set_xlabel("time (h)", fontsize=FS["label"], color=INK); ax.set_ylabel("XMEAS10 purge rate", fontsize=FS["label"], color=INK)
    ax.set_title(f"held-out Run {run}, IDV13 at 25 % magnitude", fontsize=FS["title"], color=INK, loc="left", pad=6)
    ax.legend(fontsize=FS["legend"], loc="upper left", framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(OUT / f"fig2b_trajectory_run{run}.{ext}", dpi=300, bbox_inches="tight")
    print("saved", OUT / f"fig2b_trajectory_run{run}.png")
    return fig


if __name__ == "__main__":
    matplotlib.use("Agg"); fig3(); fig2b()
