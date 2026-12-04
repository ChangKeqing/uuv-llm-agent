import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
for _f in ["regular", "bold", "italic", "bolditalic"]:
    _p = f"/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-{_f}.otf"
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
d = json.load(open("data/battery_fit.json"))
cells, s = d["cells"], d["summary"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for k, c in cells.items():
    n = np.array(c["n"]); y = np.array(c["soh"])
    ax[0].plot(n, y, "o", ms=2.5, color="#b0b0b0", mec="none")
    g = np.linspace(0, n.max(), 200)
    ax[0].plot(g, 1 - c["a"] * g ** c["b"], lw=1.2, color="#257de0", alpha=0.85)
ax[0].set_xlabel("Equivalent full cycles"); ax[0].set_ylabel("Capacity / initial capacity")
ax[0].set_title("(a) 12 NASA RW cells: reference capacities (grey) and fits (blue)", loc="left")
rng = np.random.default_rng(0)
mu = np.array([s["loga_mean"], s["b_mean"]]); sd = np.array([s["loga_std"], s["b_std"]]); r = s["corr_loga_b"]
cov = np.array([[sd[0]**2, r*sd[0]*sd[1]], [r*sd[0]*sd[1], sd[1]**2]])
ab = rng.multivariate_normal(mu, cov, 4000); a = np.exp(ab[:, 0]); b = np.clip(ab[:, 1], 0.6, 2.6)
g = np.linspace(0, 450, 200)
Y = np.clip(1 - a[:, None] * g[None, :] ** b[:, None], 0, 1)
q = np.percentile(Y, [5, 25, 50, 75, 95], axis=0)
ax[1].fill_between(g, q[0], q[4], color="#257de0", alpha=0.15, lw=0, label="5–95%", zorder=2)
ax[1].fill_between(g, q[1], q[3], color="#257de0", alpha=0.30, lw=0, label="25–75%", zorder=2)
ax[1].plot(g, q[2], color="#1a5aa6", lw=1.6, label="median", zorder=3)
ax[1].axvspan(40, 260, color="#efefef", lw=0, zorder=0)
ax[1].text(150, 0.40, "initial pack usage\nin the simulator", ha="center", fontsize=7, color="#666666")
ax[1].set_xlabel("Equivalent full cycles"); ax[1].set_title("(b) Fleet model used by the simulator", loc="left")
ax[1].legend(frameon=False, fontsize=7, loc="upper right")
for x in ax: x.set_ylim(0.3, 1.03); x.grid(axis="y", color="#e6e6e6", lw=0.6)
fig.tight_layout(w_pad=1.5); fig.savefig("paper/figs/battery_fit.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig("paper/figs/battery_fit.png", dpi=200, bbox_inches="tight")
