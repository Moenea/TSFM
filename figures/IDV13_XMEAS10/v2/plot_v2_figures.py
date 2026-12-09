"""Figures 4-7 of the manuscript (protocol v2, FAR-budgeted union), read directly from
results/budget_v2/{MAIN,beta0p5,beta2,delta0}.csv so that figure = table by construction.
Usage: PYTHONNOUSERSITE=1 python figures/IDV13_XMEAS10/v2/plot_v2_figures.py
"""
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = Path(__file__).resolve().parent
R = ["r0p01", "r0p05", "r0p1", "r0p25", "r0p5", "r1p0"]; RHO = np.array([1, 5, 10, 25, 50, 100])
IKB = "#002FA7"; INK = "#0a0a0a"; GREY_DARK = "#5c5c5c"; GREY_LIGHT = "#c4c4c2"; PAPER = "#ffffff"
# fixed categorical order; grey families carry a second encoding (marker + line style) by design
STYLE = {  # key: (label, color, marker, linestyle, lw)
    "union":          (r"Union (raw $\vee$ $\nabla$), budgeted", IKB,       "*", "-",            2.6),
    "diff":           (r"Timer-XL-$\nabla$",              "#cf6a2e", "o", "-",            1.7),
    "raw":            ("Timer-XL-raw",              "#4f8f7b", "s", "-",            1.6),
    "diff2":          (r"Timer-XL-$\nabla^{2}$",               "#7048b0", "^", "-",            1.6),
    "Time-MoE":       ("Time-MoE (zero-shot)",      "#8a8172", "D", (0, (5, 2)),    1.4),
    "Sundial":        ("Sundial (zero-shot)",       "#a89f8c", "v", (0, (5, 2)),    1.4),
    "STAConvBiLSTM":  ("STA-ConvBiLSTM",            "#6f7d87", "P", (0, (1, 1.2)),  1.2),
    "TCNTransformer": ("TCN-Transformer",           "#9aa6ad", "X", (0, (1, 1.2)),  1.2),
}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e4", "grid.linewidth": 0.5})
FS = dict(label=10.5, tick=9, legend=8.2, note=8.5, title=10.5)
MAIN = pd.read_csv(ROOT / "results/budget_v2/main.csv")
KEYS = ["union", "diff", "raw", "diff2", "Time-MoE", "Sundial", "STAConvBiLSTM", "TCNTransformer"]
def series(df, m, met): return df[df.mdl == m].set_index("rt").reindex(R)[met].to_numpy()
def curve(ax, df, key, met, big=False):
    lab, c, mk, ls, lw = STYLE[key]
    y = series(df, key, met)
    ax.plot(RHO, y, color=c, ls=ls, lw=lw, marker=mk, ms=(9 if key == "union" else 5.5),
            mfc=(c if key == "union" else PAPER), mew=1.2, label=lab, zorder=(6 if key == "union" else 3))
def xaxis(ax):
    ax.set_xscale("log"); ax.set_xticks(RHO); ax.set_xticklabels([f"{r}%" for r in RHO], fontsize=FS["tick"])
    ax.set_xlabel("training-subset ratio ρ (log scale)", fontsize=FS["label"], color=INK)
    ax.tick_params(axis="y", labelsize=FS["tick"])
def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    print("saved", OUT / f"{name}.png")
KEYS = ["union", "diff", "raw", "diff2", "Time-MoE", "Sundial", "STAConvBiLSTM", "TCNTransformer"]

def fig4(show=False):
    # ---- Fig. 4: recall vs rho
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k in KEYS: curve(ax, MAIN, k, "recall")
    xaxis(ax); ax.set_ylim(0, 1); ax.set_ylabel("prognostic recall", fontsize=FS["label"], color=INK)
    ax.legend(fontsize=FS["legend"], ncol=2, loc="lower right", framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    ax.text(1.0, 0.97, "confirmed alarms (k = 3), H = 5, C = 10, budget β = 1 %", fontsize=FS["note"], color=GREY_DARK, style="italic", va="top")
    save(fig, "fig4_recall_vs_rho")
    return fig

def fig5(show=False):
    # ---- Fig. 5: (a) FAR, (b) lead
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axa.axhspan(0, 0.01, color="#2e8b57", alpha=0.09, zorder=0); axa.axhline(0.01, color="#a03a2e", lw=1.2, ls=(0, (6, 3)), zorder=2)
    axa.text(1.0, 0.0103, "FAR budget β = 1 %", fontsize=FS["note"], color="#a03a2e", va="bottom")
    for k in KEYS: curve(axa, MAIN, k, "FAR"); curve(axb, MAIN, k, "lead_min")
    xaxis(axa); xaxis(axb); axa.set_ylim(0, 0.02); axb.set_ylim(9, 15)
    axa.set_ylabel("false prognosis rate in normal operation (FAR)", fontsize=FS["label"], color=INK)
    axb.set_ylabel("mean lead time over anticipated onsets (min)", fontsize=FS["label"], color=INK)
    axa.set_title("(a)", fontsize=FS["title"], loc="left", pad=8); axb.set_title("(b)", fontsize=FS["title"], loc="left", pad=8)
    axa.legend(fontsize=FS["legend"], ncol=2, loc="upper right", framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    axb.legend(fontsize=FS["legend"], ncol=2, loc="lower right", framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    save(fig, "fig5_far_lead_vs_rho")
    return fig

def fig6(show=False):
    # ---- Fig. 6: recall vs FAR operating points of the union at three budgets + plant-limit decision
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvspan(0, 0.01, color="#2e8b57", alpha=0.08, zorder=0); ax.axvline(0.01, color="#a03a2e", lw=1.2, ls=(0, (6, 3)), zorder=2)
    ax.text(0.0102, 0.42, "β = 1 %", color="#a03a2e", fontsize=FS["note"], va="bottom")
    sizes = np.linspace(40, 190, 6)
    for name, lab, c, mk in [("beta0p5", "Union, β = 0.5 %", "#7fa3e0", "*"), ("main", "Union, β = 1 %", IKB, "*"),
                             ("beta2", "Union, β = 2 %", "#1b4fc9", "*"), ("delta0", "Union, plant limit only (δ = 0)", GREY_DARK, "o")]:
        df = pd.read_csv(ROOT / f"results/budget_v2/{name}.csv"); fx, ry = series(df, "union", "FAR"), series(df, "union", "recall")
        for i in range(6):
            ax.scatter(fx[i], ry[i], s=sizes[i] * (1.3 if mk == "*" else 0.8), marker=mk, c=c, edgecolor="white", lw=0.8, zorder=5)
        ax.scatter([], [], s=90, marker=mk, c=c, label=lab)
    for k in ["diff", "raw", "Time-MoE", "Sundial", "STAConvBiLSTM", "TCNTransformer"]:
        lab, c, mk, _, _ = STYLE[k]; fx, ry = series(MAIN, k, "FAR"), series(MAIN, k, "recall")
        for i in range(6):
            ax.scatter(fx[i], ry[i], s=sizes[i] * 0.55, marker=mk, c=PAPER, edgecolor=c, lw=1.1, zorder=4)
        ax.scatter([], [], s=55, marker=mk, c=PAPER, edgecolor=c, lw=1.1, label=lab + ", β = 1 %")
    for i, r in enumerate(RHO):
        ax.scatter([], [], s=sizes[i] * 0.6, marker="o", c="#bdbdbb", edgecolor="white", label=f"ρ = {r}%")
    ax.set_xlim(-0.0005, 0.024); ax.set_ylim(0, 1)
    ax.set_xlabel("false prognosis rate in normal operation (FAR)", fontsize=FS["label"], color=INK)
    ax.set_ylabel("prognostic recall", fontsize=FS["label"], color=INK)
    ax.legend(fontsize=7.6, ncol=1, loc="center left", bbox_to_anchor=(1.02, 0.5), framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    save(fig, "fig6_recall_vs_far")
    return fig

def fig7(show=False):
    # ---- Fig. 7: MSE vs rho
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhspan(0.47, 0.49, color="#bdbdbb", alpha=0.35, zorder=0)
    ax.text(100, 0.495, "collapsed supervised baselines (CNN-LSTM, DiPCA-LSTM, LSTM-GRU)", fontsize=8, color=GREY_DARK, va="bottom", ha="right", style="italic")
    for k in KEYS: curve(ax, MAIN, k, "MSE_H_x1e3")
    xaxis(ax); ax.set_ylim(0, 0.55); ax.set_ylabel("horizon-mean MSE ×10³", fontsize=FS["label"], color=INK)
    ax.legend(fontsize=FS["legend"], ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.76), framealpha=0.95, facecolor=PAPER, edgecolor=GREY_LIGHT)
    save(fig, "fig7_mse_vs_rho")
    return fig

def main():
    for f in (fig4, fig5, fig6, fig7):
        fig = f(); plt.close(fig)


if __name__ == "__main__":
    matplotlib.use("Agg"); main()
