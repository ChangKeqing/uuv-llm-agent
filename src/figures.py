"""Publication figures (vector PDF + PNG preview). All values read from results/*.jsonl and results/*.json."""
import json, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ["regular", "bold", "italic", "bolditalic"]:
    _p = f"/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-{_f}.otf"
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(__file__), "..")
R, F = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper", "figs")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#191919", "text.color": "#191919", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
INK2, GRID = "#666666", "#e6e6e6"
# fixed categorical order (slot 1..5) + marker shape as secondary encoding
STY = {"milp": ("#257de0", "s", "MILP"), "claude:llm": ("#f47230", "^", "Pure LLM"),
       "claude:llmv": ("#00b894", "o", "LLM + verifier"), "claude:hyb": ("#f2a600", "D", "LLM extractor + MILP"),
       "oracle": ("#ee7fac", "v", "Oracle-reading MILP")}
ORDER = ["milp", "claude:llm", "claude:hyb", "oracle", "claude:llmv"]
FAM = ["nominal", "stale", "unseen", "ambiguous"]
FAML = ["Nominal", "Stale /\nmissing", "Unseen\nevents", "Ambiguous\ninstructions"]
W1, W2 = 3.5, 7.2   # single / double column width (in)


def load():
    rows = []
    for f in ["main_opt_v3.jsonl", "main_claude.jsonl", "main_hyb_v3.jsonl", "main_qwen.jsonl"]:
        for l in open(os.path.join(R, f)):
            s = json.loads(l)["summary"]
            if (f == "main_claude.jsonl" and s["policy"] == "claude:hyb") or s["family"] == "field":
                continue
            rows.append(s)
    return pd.DataFrame(rows)


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
    return x.mean(), h


def save(fig, name):
    fig.savefig(os.path.join(F, name + ".pdf")); fig.savefig(os.path.join(F, name + ".png"), dpi=200); plt.close(fig)


df = load()
main = df[df.policy.isin(ORDER)]

# ---------------------------------------------------------------- Fig: overview (risk vs completion)
fig, ax = plt.subplots(figsize=(W1, 2.8))
ax.axvspan(5.0, 7.6, color="#f3f3f3", lw=0, zorder=0)
ax.axvline(5.0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.text(5.15, 89.0, "above limit\n" + r"($\varepsilon$ = 5%)", fontsize=6.8, color=INK2, va="top")
lab_xy = {"claude:llmv": (0.95, 88.4), "claude:hyb": (2.55, 85.6), "claude:llm": (2.85, 82.9),
          "oracle": (-0.2, 77.2), "milp": (5.65, 84.2)}
for p in ORDER:
    g = main[main.policy == p]
    (xm, xh), (ym, yh) = ci(100 * g.risk_violation_rate), ci(100 * g.task_completion)
    c, mk, nm = STY[p]
    ax.errorbar(xm, ym, xerr=xh, yerr=yh, fmt="none", ecolor=c, elinewidth=0.8, alpha=0.55, capsize=0, zorder=2)
    ax.plot(xm, ym, mk, ms=6.5, mfc=c, mec="white", mew=1.0, zorder=3)
    tx, ty = lab_xy[p]
    ax.annotate(f"{nm}\n{g.losses.mean()+1e-9:.2f} losses/deployment", (xm, ym), xytext=(tx, ty), textcoords="data",
                fontsize=6.6, ha="left", va="center", color="#191919", linespacing=1.05,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=1, shrinkB=4))
ax.set_xlim(-0.3, 7.6); ax.set_ylim(76.4, 89.5)
ax.set_xlabel("Sorties above the risk limit (%)"); ax.set_ylabel("Task completion (%)")
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "overview")

# ---------------------------------------------------------------- Fig: by family (dot-whisker small multiples)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55))
spec = [("task_completion", "(a) Task completion (%)", 100), ("risk_violation_rate", "(b) Sorties above the risk limit (%)", 100),
        ("losses", "(c) Vehicle losses per deployment", 1)]
off = np.linspace(-0.28, 0.28, len(ORDER))
for ax, (m, title, sc) in zip(axs, spec):
    for k, p in enumerate(ORDER):
        c, mk, nm = STY[p]
        for j, f in enumerate(FAM):
            mu, h = ci(sc * main[(main.policy == p) & (main.family == f)][m])
            ax.errorbar(j + off[k], mu, yerr=h, fmt=mk, ms=5, mfc=c, mec="white", mew=0.6, ecolor=c, elinewidth=0.9,
                        capsize=0, zorder=3, label=nm if j == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels(FAML, fontsize=7)
    for j in range(1, 4):
        ax.axvline(j - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.set_title(title, loc="left", pad=4); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
axs[0].set_ylim(55, 100); axs[1].set_ylim(-0.5, 18); axs[2].set_ylim(-0.1, 3.9)
axs[1].axhline(5, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
axs[1].text(3.45, 5.3, r"$\varepsilon$", fontsize=7.5, color=INK2, ha="right", va="bottom")
h = [Line2D([], [], marker=STY[p][1], ls="none", mfc=STY[p][0], mec="white", ms=6, label=STY[p][2]) for p in ORDER]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05), handletextpad=0.3, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
save(fig, "results_family")

# ---------------------------------------------------------------- Fig: verifier outcomes + reading fidelity
a = json.load(open(os.path.join(R, "analysis.json")))
fid = json.load(open(os.path.join(R, "reading_fidelity.json")))["overall"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.2), gridspec_kw=dict(width_ratios=[1.05, 1]))
cats = [("Accepted at once", "#00b894"), ("Accepted after revision", "#84d9c4"), ("Safe projection", "#c9c9c9")]
rowsv = []
for p, lab in [("claude:llmv", "Claude Sonnet 5.5"), ("qwen:llmv", "Qwen3.5-4B")]:
    v = a["verifier"][p]
    acc1 = v["first_accept"]; proj = v["projected"]; rev = 1 - acc1 - proj
    rowsv.append((lab, [acc1, rev, proj]))
for i, (lab, vals) in enumerate(rowsv[::-1]):
    left = 0
    for (cn, cc), v in zip(cats, vals):
        ax1.barh(i, 100 * v, left=left, height=0.52, color=cc, edgecolor="white", linewidth=1.0)
        if v > 0.06:
            ax1.text(left + 50 * v, i, f"{100*v:.0f}%", ha="center", va="center", fontsize=7, color="#191919")
        left += 100 * v
ax1.set_yticks([0, 1]); ax1.set_yticklabels([r[0] for r in rowsv[::-1]])
ax1.set_xlim(0, 100); ax1.set_xlabel("Share of daily decisions (%)"); ax1.tick_params(axis="y", length=0)
ax1.spines["left"].set_visible(False)
ax1.set_title("(a) Outcome of the verification loop", loc="left", pad=4)
ax1.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in cats], [n for n, _ in cats], loc="upper center",
           bbox_to_anchor=(0.45, -0.3), ncol=3, frameon=False, handlelength=1.0, columnspacing=1.0)
arms = [("claude:llm", "Pure LLM", "#f47230", "^"), ("claude:hyb", "Extractor", "#f2a600", "D"), ("claude:llmv", "LLM + verifier", "#00b894", "o")]
qarms = [("qwen:llm", "#f47230", "^"), ("qwen:llmv", "#00b894", "o")]
kinds = [("flag", "Leak / fault\nflags"), ("comm", "Operator\ncommitments"), ("upd", "Distance /\nwindow updates")]
off = np.linspace(-0.22, 0.22, 3)
for k, (p, nm, c, mk) in enumerate(arms):
    ax2.plot([j + off[k] for j in range(3)], [fid[p][kk]["recall"] for kk, _ in kinds], mk, ms=5, mfc=c, mec="white", mew=0.7,
             ls="none", label=f"{nm} (Claude)")
for p, c, mk in qarms:
    k = 0 if p == "qwen:llm" else 2
    ax2.plot([j + off[k] for j in range(3)], [fid[p][kk]["recall"] for kk, _ in kinds], mk, ms=5, mfc="white", mec=c, mew=1.0, ls="none")
ax2.set_xticks(range(3)); ax2.set_xticklabels([n for _, n in kinds]); ax2.tick_params(axis="x", length=0)
ax2.set_ylim(0.2, 1.03); ax2.set_ylabel("Recall vs. perfect reading")
ax2.grid(axis="y", color=GRID, lw=0.5); ax2.set_axisbelow(True)
ax2.set_title("(b) Reading fidelity", loc="left", pad=4)
hd = [Line2D([], [], marker=mk, ls="none", mfc=c, mec="white", ms=5, label=nm) for _, nm, c, mk in arms] + \
     [Line2D([], [], marker="o", ls="none", mfc="white", mec="#666666", ms=5, label="hollow = Qwen3.5-4B")]
ax2.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.9)
fig.tight_layout(w_pad=2.5)
save(fig, "verifier_reading")
print("figures written")
