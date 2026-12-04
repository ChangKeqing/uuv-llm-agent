"""Aggregate experiment logs -> tables, figures, statistics (all numbers in the paper come from here)."""
import json, glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = ["main_opt_v3.jsonl", "main_claude.jsonl", "main_hyb_v3.jsonl", "main_qwen.jsonl", "rep_claude.jsonl",
         "field_claude.jsonl", "main_opt_v2.jsonl", "realtext_opt.jsonl", "realtext_claude.jsonl"]
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")
rows, days = [], []
for f in FILES:
    p = os.path.join(R, f)
    if not os.path.exists(p):
        continue
    for l in open(p):
        r = json.loads(l)
        s = r["summary"]; s["src"] = f
        if f == "main_opt_v2.jsonl":
            if s["policy"] != "milp":
                continue
            s["policy"] = "milp_v2"        # MILP without the inspection action (previous baseline)
        rows.append(s)
        for d in r["days"]:
            days.append(dict(src=f, policy=s["policy"], family=s["family"], seed=s["seed"], rep=s["rep"], day=d["day"],
                             verdicts=d["meta"].get("verdicts"), issues=d["meta"].get("issues"),
                             shadow=d["meta"].get("shadow_verdict"), shadow_issues=d["meta"].get("shadow_issues"),
                             final=d["meta"].get("final"), latency=d["meta"].get("latency"), events=d["events"],
                             parse_fail=d["meta"].get("parse_fail", 0), llm_calls=d["meta"].get("llm_calls", 0)))
df = pd.DataFrame(rows)
dd_all = pd.DataFrame(days)
dd = dd_all[~dd_all.family.isin(["field", "realtext"])]
df["loss_cost"] = df["losses"] * 120000
df["maint_cost"] = df["support_cost"] - df["loss_cost"]
NAMES = {"milp": "MILP (structured only)", "milp_v2": "MILP without inspection", "claude:llm": "Pure LLM (Claude)", "claude:llmv": "LLM + verifier (Claude)",
         "claude:hyb": "LLM extractor + MILP (Claude)", "oracle": "Oracle-reading MILP",
         "qwen:llm": "Pure LLM (Qwen)", "qwen:llmv": "LLM + verifier (Qwen)"}
ORDER = ["milp", "milp_v2", "claude:llm", "claude:llmv", "claude:hyb", "oracle", "qwen:llm", "qwen:llmv"]
FAM = ["nominal", "stale", "unseen", "ambiguous"]
M = ["task_completion", "risk_violation_rate", "losses", "support_cost", "instr_violation_rate", "mean_latency_s"]
df = df[~((df.src == "main_claude.jsonl") & (df.policy == "claude:hyb"))]   # v1 hyb (H=3 MILP) superseded by main_hyb_v2
textfam = df[df.family.isin(["field", "realtext"])]
df = df[~df.family.isin(["field", "realtext"])]
main = df[(df.rep == 0) & (df.src != "rep_claude.jsonl")]


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


summ = {}
for p in ORDER:
    g = main[main.policy == p]
    if g.empty:
        continue
    summ[p] = {m: dict(mean=float(g[m].mean()), lo=ci(g[m])[0], hi=ci(g[m])[1], n=int(len(g))) for m in M}
    summ[p]["llm_cost_usd_per_episode"] = float(g["llm_cost"].mean())
    rr = g["verifier_first_reject_rate"].dropna()
    summ[p]["first_reject_rate"] = float(rr.mean()) if len(rr) else None
    summ[p]["projected_days"] = int(g["projected_days"].sum())
    summ[p]["parse_fail"] = int(g["parse_fail"].sum())
    summ[p]["episodes"] = int(len(g))

# paired tests vs MILP on identical (family, seed) scenarios
tests = {}
base = main[main.policy == "milp"].set_index(["family", "seed"])
better_dir = dict(task_completion=1, risk_violation_rate=-1, losses=-1, support_cost=-1, instr_violation_rate=-1, mean_latency_s=-1)
for p in ORDER:
    if p == "milp":
        continue
    g = main[main.policy == p].set_index(["family", "seed"])
    idx = g.index.intersection(base.index)
    if len(idx) < 3:
        continue
    tests[p] = {}
    for m in M:
        a, b = g.loc[idx, m].values.astype(float), base.loc[idx, m].values.astype(float)
        d = a - b
        try:
            w = stats.wilcoxon(a, b, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
        except ValueError:
            w = 1.0
        tests[p][m] = dict(n=int(len(idx)), mean_diff=float(d.mean()), p_wilcoxon=float(w),
                           better=bool(better_dir[m] * d.mean() > 0 and w < 0.05),
                           worse=bool(better_dir[m] * d.mean() < 0 and w < 0.05))
    # per-family robustness
    tests[p]["by_family"] = {}
    for f in FAM:
        ii = [k for k in idx if k[0] == f]
        if len(ii) < 2:
            continue
        tests[p]["by_family"][f] = {m: float((g.loc[ii, m].values - base.loc[ii, m].values).mean()) for m in M}

# verifier diagnostics
diag = {}
for p in ["claude:llmv", "qwen:llmv"]:
    x = dd[(dd.policy == p) & (dd.src != "rep_claude.jsonl")]
    if x.empty:
        continue
    first = x.verdicts.dropna().apply(lambda v: v[0])
    cats = {}
    for iss in x.issues.dropna():
        if not iss:
            continue
        for i in iss[0]:
            k = i.split(":")[0]
            cats[k] = cats.get(k, 0) + 1
    diag[p] = dict(days=int(len(x)), first_accept=float((first == "ACCEPT").mean()),
                   first_revise=float((first == "REVISE").mean()), first_reject=float((first == "REJECT").mean()),
                   accepted_after_revision=float(((x.final == "accepted") & x.verdicts.apply(lambda v: v is not None and len(v) > 1)).mean()),
                   projected=float((x.final == "projected").mean()), first_round_findings=cats,
                   mean_calls_per_day=float(x.llm_calls.mean()))
for p in ["claude:llm", "qwen:llm"]:
    x = dd[(dd.policy == p)]
    if x.empty:
        continue
    cats = {}
    for iss in x.shadow_issues.dropna():
        for i in iss:
            k = i.split(":")[0]
            cats[k] = cats.get(k, 0) + 1
    diag[p] = dict(days=int(len(x)), shadow_accept=float((x.shadow == "ACCEPT").mean()), shadow_findings=cats)

# run-to-run variability (replicates)
rep = df[(df.policy == "claude:llmv")]
var = None
if (df.src == "rep_claude.jsonl").any():
    k = rep.groupby(["family", "seed"]).filter(lambda g: len(g) > 1)
    var = {m: float(k.groupby(["family", "seed"])[m].std().mean()) for m in ["task_completion", "risk_violation_rate", "losses"]}
    var["n_groups"] = int(k.groupby(["family", "seed"]).ngroups); var["runs_per_group"] = float(k.groupby(["family", "seed"]).size().mean())
    var["between_seed_sd"] = {m: float(main[main.policy == "claude:llmv"][m].std()) for m in ["task_completion", "risk_violation_rate", "losses"]}

res = dict(summary=summ, tests=tests, verifier=diag, replicate_sd=var,
           by_family=main.groupby(["policy", "family"])[M].mean().reset_index().to_dict("records"),
           total_llm_cost=float(df.llm_cost.sum()))
json.dump(res, open(os.path.join(R, "analysis.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ tables
def fmt(p, m, k=3, pct=False):
    s = summ[p][m]
    f = (lambda v: f"{100*v+1e-9:.1f}") if pct else (lambda v: f"{v+1e-9:.{k}f}")
    return f"\\shortstack{{{f(s['mean'])}\\\\[-1pt]{{\\tiny [{f(s['lo'])}, {f(s['hi'])}]}}}}"

lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Method & Compl.\ (\%) & Viol.\ (\%) & Losses/ep. & Cost (k\$) & Instr.\ (\%) & Lat.\ (s) \\", r"\midrule"]
for p in ["milp", "claude:llm", "claude:hyb", "claude:llmv", "oracle"]:
    if p not in summ:
        continue
    s = summ[p]
    if p == "oracle":
        lines.append(r"\midrule")
    lines.append(f"{NAMES[p]} {{\\tiny ($n={s['episodes']}$)}} & {fmt(p,'task_completion',pct=True)} & {fmt(p,'risk_violation_rate',pct=True)} & "
                 f"{fmt(p,'losses',2)} & \\shortstack{{{s['support_cost']['mean']/1000:.1f}\\\\[-1pt]{{\\tiny [{s['support_cost']['lo']/1000:.1f}, {s['support_cost']['hi']/1000:.1f}]}}}} & "
                 f"{fmt(p,'instr_violation_rate',pct=True)} & {s['mean_latency_s']['mean']:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_main.tex"), "w").write("\n".join(lines))

lines = [r"\begin{tabular}{llcccc}", r"\toprule", r"Family & Method & Completion (\%) & Risk viol.\ (\%) & Losses / ep. & Instr.\ viol.\ (\%) \\", r"\midrule"]
for f in FAM:
    first = True
    for p in [q for q in ORDER if q != "milp_v2"]:
        g = main[(main.policy == p) & (main.family == f)]
        if g.empty:
            continue
        lines.append(f"{({'nominal': 'Nominal', 'stale': 'Stale / missing', 'unseen': 'Unseen events', 'ambiguous': 'Ambiguous'}[f]) if first else ''} & {NAMES[p]} & {100*g.task_completion.mean():.1f} & {100*g.risk_violation_rate.mean():.1f} & "
                     f"{g.losses.mean():.2f} & {100*g.instr_violation_rate.mean():.1f} \\\\")
        first = False
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
open(os.path.join(OUT, "tab_family.tex"), "w").write("\n".join(lines))

# figures are produced by src/figures.py
print(json.dumps({p: {m: round(summ[p][m]["mean"], 4) for m in M} | {"n": summ[p]["episodes"], "usd": round(summ[p]["llm_cost_usd_per_episode"], 3)} for p in summ}, indent=1))
print(json.dumps({p: {m: (round(v["mean_diff"], 4), round(v["p_wilcoxon"], 4), "BETTER" if v["better"] else ("WORSE" if v["worse"] else "")) for m, v in t.items() if m != "by_family"} for p, t in tests.items()}, indent=1))
print(json.dumps(diag, indent=1))
print("total LLM cost", res["total_llm_cost"], "replicate sd", var)

# head-to-head: proposed method vs every other arm (paired on identical scenarios)
h2h = {}
P0 = main[main.policy == "claude:llmv"].set_index(["family", "seed"])
for p in ["milp", "claude:llm", "claude:hyb", "oracle"]:
    g = main[main.policy == p].set_index(["family", "seed"])
    idx = g.index.intersection(P0.index)
    h2h[p] = {}
    for m in M:
        a, b = P0.loc[idx, m].values.astype(float), g.loc[idx, m].values.astype(float)
        try:
            w = stats.wilcoxon(a, b, zero_method="zsplit").pvalue if np.any(a != b) else 1.0
        except ValueError:
            w = 1.0
        h2h[p][m] = dict(diff=float((a - b).mean()), p=float(w))
res["llmv_vs"] = h2h
json.dump(res, open(os.path.join(R, "analysis.json"), "w"), indent=1, default=float)
print(json.dumps({p: {m: (round(v["diff"], 4), round(v["p"], 4)) for m, v in d.items()} for p, d in h2h.items()}, indent=0))

# ------------------------------------------------------------------ field-style text (MaintNorm) vs templated text
def text_family(fam):
    field = textfam[textfam.family == fam]
    FIELD = {}
    nom = main[main.family == "nominal"].set_index(["policy", "seed"])
    for p in ["milp", "claude:llm", "claude:hyb", "claude:llmv", "oracle"]:
        g = field[field.policy == p].set_index("seed")
        if g.empty:
            continue
        r = dict(n=int(len(g)))
        for m in M:
            fv = g[m].values.astype(float)
            nv = np.array([nom.loc[(p, sd), m] for sd in g.index], float)
            try:
                w = stats.wilcoxon(fv, nv, zero_method="zsplit").pvalue if np.any(fv != nv) else 1.0
            except ValueError:
                w = 1.0
            r[m] = dict(field=float(fv.mean()), nominal=float(nv.mean()), diff=float((fv - nv).mean()), p=float(w))
        r["llm_cost"] = float(g["llm_cost"].mean())
        FIELD[p] = r
    F0 = field[field.policy == "claude:llmv"].set_index("seed")
    for p in ["milp", "claude:llm", "claude:hyb", "oracle"]:
        g = field[field.policy == p].set_index("seed")
        idx = g.index.intersection(F0.index)
        if len(idx) < 3 or p not in FIELD:
            continue
        FIELD[p]["llmv_minus"] = {}
        for m in M:
            a_, b_ = F0.loc[idx, m].values.astype(float), g.loc[idx, m].values.astype(float)
            try:
                w = stats.wilcoxon(a_, b_, zero_method="zsplit").pvalue if np.any(a_ != b_) else 1.0
            except ValueError:
                w = 1.0
            FIELD[p]["llmv_minus"][m] = dict(diff=float((a_ - b_).mean()), p=float(w))
    fd = dd_all[dd_all.family == fam]
    x = fd[fd.policy == "claude:llmv"]
    if not x.empty:
        first = x.verdicts.dropna().apply(lambda v: v[0])
        FIELD["verifier"] = dict(first_accept=float((first == "ACCEPT").mean()), projected=float((x.final == "projected").mean()),
                                 v2_rejections=int(sum(sum(1 for i in (iss[0] if iss else []) if i.startswith("V2")) for iss in x.issues.dropna())))

    return FIELD


res["field"] = text_family("field")
res["realtext"] = text_family("realtext")
FIELD = res["field"]
json.dump(res, open(os.path.join(R, "analysis.json"), "w"), indent=1, default=float)
for _fam in ("field", "realtext"):
    FIELD = res[_fam]
    print(_fam.upper(), json.dumps({p: ({m: (round(v["nominal"], 4), round(v["field"], 4), round(v["p"], 3)) for m, v in r.items() if isinstance(v, dict) and "field" in v} if p != "verifier" else r) for p, r in FIELD.items()}, indent=0))
