"""Write the remaining LaTeX tables from results/*.json (no hand-typed numbers)."""
import json, os
ROOT = os.path.join(os.path.dirname(__file__), "..")
R, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "paper")
a = json.load(open(os.path.join(R, "analysis.json")))
NAMES = {"milp": "MILP (structured only)", "claude:llm": "Pure LLM", "claude:hyb": "LLM extractor + MILP",
         "oracle": "Oracle-reading MILP", "claude:llmv": "LLM + verifier", "qwen:llm": "Pure LLM (Qwen)", "qwen:llmv": "LLM + verifier (Qwen)"}
M = [("task_completion", "Compl.", 100, 1), ("risk_violation_rate", "Viol.", 100, 2), ("losses", "Losses", 1, 2),
     ("support_cost", "Cost (k\\$)", 1e-3, 1), ("instr_violation_rate", "Instr.", 100, 1), ("mean_latency_s", "Lat. (s)", 1, 1)]


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


VS = [("milp", "MILP"), ("claude:llm", "Pure LLM"), ("claude:hyb", "Extractor + MILP"), ("oracle", "Oracle-reading MILP")]
MLAB = {"task_completion": "Task completion (pp)", "risk_violation_rate": "Sorties above limit (pp)", "losses": "Losses per deployment",
        "support_cost": "Support cost (k\\$)", "instr_violation_rate": "Instruction violations (pp)", "mean_latency_s": "Latency (s)"}
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Paired differences, LLM + verifier minus each other method, on the same 40 scenarios (Claude Sonnet~5.5 for all LLM arms). $p$: Wilcoxon signed-rank test. pp = percentage points. Negative differences are improvements except for task completion.}",
     r"\label{tab:h2h}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "rr" * len(VS) + "}", r"\toprule",
     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{vs.\\ {n}}}" for _, n in VS) + r" \\",
     " ".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(VS))),
     "Metric & " + " & ".join(["$\\Delta$ & $p$"] * len(VS)) + r" \\", r"\midrule"]
for m, _, sc, k in M:
    cells = []
    for p, _ in VS:
        d = a["llmv_vs"][p][m]
        cells += [f"{d['diff']*sc+1e-12:+.{k}f}".replace('-', '$-$'), pv(d["p"])]
    L.append(f"{MLAB[m]} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_h2h.tex"), "w").write("\n".join(L))

fid = json.load(open(os.path.join(R, "reading_fidelity.json")))["overall"]
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Reading fidelity: typed facts produced by the LLM compared with a perfect reading of the visible messages, over all decision epochs (only facts still in force are scored). P = precision, R = recall.}",
     r"\label{tab:fidelity}", r"\small", r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Method & \multicolumn{2}{c}{Leak / fault flags} & \multicolumn{2}{c}{Operator commitments} & \multicolumn{2}{c}{Distance / window updates} \\",
     r" & P & R & P & R & P & R \\", r"\midrule"]
for p in ["claude:llm", "claude:hyb", "claude:llmv", "qwen:llm", "qwen:llmv"]:
    if p not in fid:
        continue
    f = fid[p]
    L.append(f"{NAMES[p]} & " + " & ".join(f"{f[k]['precision']:.2f} & {f[k]['recall']:.2f}" for k in ("flag", "comm", "upd")) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_fidelity.tex"), "w").write("\n".join(L))
open(os.path.join(OUT, "tab_fidelity_body.tex"), "w").write("\n".join(L[L.index(r"\begin{tabular}{lcccccc}"):L.index(r"\end{tabular}") + 1]))

am = json.load(open(os.path.join(R, "action_mix.json")))
cols = [("A", "Sector A"), ("B", "Sector B"), ("standby", "Standby"), ("inspect", "Inspect"), ("seal_repair", "Seal rep."),
        ("battery_swap", "Pack swap"), ("LOSS_flood", "Flooding"), ("LOSS_energy", "Energy")]
L = [r"\begin{table}[t]", r"\centering", r"\caption{Actions and losses by cause per 14-day deployment, averaged over the 40 scenarios (LLM arms: Claude Sonnet~5.5).}", r"\label{tab:actions}",
     r"\small", r"\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
     r" & \multicolumn{6}{c}{Actions per deployment} & \multicolumn{2}{c}{Losses by cause} \\", r"\cmidrule(lr){2-7} \cmidrule(lr){8-9}",
     "Method & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
for p in ["milp", "claude:llm", "claude:hyb", "claude:llmv", "oracle"]:
    if p not in am.get("A", {}):
        continue
    L.append(f"{NAMES[p]} & " + " & ".join(f"{am.get(c, {}).get(p, 0):.2f}" for c, _ in cols) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_actions.tex"), "w").write("\n".join(L))
print("tables written")

# open-weight comparison on seed-0 scenarios
import pandas as pd
rows = []
for f in ["main_opt_v3.jsonl", "main_claude.jsonl", "main_qwen.jsonl"]:
    for l in open(os.path.join(R, f)):
        s = json.loads(l)["summary"]
        if s["seed"] == 0 and s["family"] != "field" and s["policy"] in ("milp", "oracle", "claude:llm", "claude:llmv", "qwen:llm", "qwen:llmv"):
            rows.append(s)
d = pd.DataFrame(rows).groupby("policy").mean(numeric_only=True)
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Method & Compl.\ (\%) & Viol.\ (\%) & Losses/ep. & Cost (k\$) & Instr.\ (\%) & Lat.\ (s) \\", r"\midrule"]
for p in ["milp", "oracle", "claude:llm", "claude:llmv", "qwen:llm", "qwen:llmv"]:
    x = d.loc[p]
    nm = NAMES[p] if p.startswith("qwen") or p in ("milp", "oracle") else NAMES[p] + " (Claude)"
    L.append(f"{nm} & {100*x.task_completion:.1f} & {100*x.risk_violation_rate:.1f} & {x.losses:.2f} & {x.support_cost/1000:.1f} & "
             f"{100*x.instr_violation_rate:.1f} & {x.mean_latency_s:.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "tab_qwen.tex"), "w").write("\n".join(L))
print("qwen table written")

# templated vs field-style vs real-sentence text on the same 10 nominal scenarios
F, RT = a["field"], a["realtext"]
fid_all = json.load(open(os.path.join(R, "reading_fidelity.json")))
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{The same 10 nominal scenarios (identical latent events and random numbers) with three kinds of message text: templated (T), field-style wording (F) and real work-order sentences as the body of every vehicle note (R). Flag recall: share of leak and fault indications in force that the LLM reported. $p$: Wilcoxon signed-rank test on completion against templated text. MILP and oracle-reading MILP do not read the text.}",
     r"\label{tab:field}", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lccccccccccc}", r"\toprule",
     r" & \multicolumn{5}{c}{Completion (\%)} & \multicolumn{3}{c}{Viol.\ (\%)} & \multicolumn{3}{c}{Flag recall} \\",
     r"\cmidrule(lr){2-6} \cmidrule(lr){7-9} \cmidrule(lr){10-12}",
     r"Method & T & F & $p$ & R & $p$ & T & F & R & T & F & R \\", r"\midrule"]
for p in ["milp", "claude:llm", "claude:hyb", "claude:llmv", "oracle"]:
    if p not in F or p not in RT:
        continue
    f, rr = F[p], RT[p]
    fr = lambda k: (f"{fid_all[k][p]['flag']['recall']:.2f}" if p in fid_all.get(k, {}) else "--")
    pp = lambda r_: ('--' if p in ('milp', 'oracle') else pv(r_['task_completion']['p']))
    L.append(f"{NAMES[p]} & {100*f['task_completion']['nominal']:.1f} & {100*f['task_completion']['field']:.1f} & {pp(f)} & "
             f"{100*rr['task_completion']['field']:.1f} & {pp(rr)} & "
             f"{100*f['risk_violation_rate']['nominal']:.2f} & {100*f['risk_violation_rate']['field']:.2f} & {100*rr['risk_violation_rate']['field']:.2f} & "
             f"{fr('nominal')} & {fr('field')} & {fr('realtext')} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_field.tex"), "w").write("\n".join(L))
print("text table written")

# MILP with and without the inspection action (appendix)
S, T = a["summary"], a["tests"]["milp_v2"]
L = [r"\begin{table}[h]", r"\centering",
     r"\caption{The MILP baseline with and without the inspection action, on the 40 main scenarios. $p$: Wilcoxon signed-rank test.}",
     r"\label{tab:milpv}", r"\small", r"\begin{tabular}{lccc}", r"\toprule", r"Metric & Without inspection & With inspection & $p$ \\", r"\midrule"]
for m, lab, sc, k in M:
    L.append(f"{MLAB[m]} & {S['milp_v2'][m]['mean']*sc+1e-9:.{k}f} & {S['milp'][m]['mean']*sc+1e-9:.{k}f} & {pv(T[m]['p_wilcoxon'])} \\\\"
             .replace("(pp)", "(\\%)"))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "tab_milpv.tex"), "w").write("\n".join(L))
print("milp versions table written")
