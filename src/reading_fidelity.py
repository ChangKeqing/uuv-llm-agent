"""Reading fidelity: replay logged episodes and compare the LLM's typed reading of the messages
(risk_flags, info_updates, commitments) with the perfect reading derived from hidden message tags."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from sim import Scenario, Episode, Degradation
from agents import oracle_reading
from verifier import canon
ROOT = os.path.join(os.path.dirname(__file__), "..")
DEG = Degradation(os.path.join(ROOT, "data", "battery_fit.json"))


def norm_flags(fl):
    out = set()
    for f in fl or []:
        if isinstance(f, dict) and f.get("type") in ("seal_leak", "nav_fault"):
            out.add((canon(str(f.get("vehicle"))), f["type"]))
    return out


def in_force(t, day):
    if t[0] == "min_coverage":
        return day <= t[4]
    if t[0] == "hold":
        return day <= t[3]
    if t[0] == "swap_ban":
        return day < t[1]
    if t[0] == "dist":
        return day <= t[4]
    if t[0] == "win":
        return day <= max(t[1]) if t[1] else False
    return True


def norm_comm(cm, day):
    out = set()
    for c in cm or []:
        try:
            if c["type"] == "min_coverage":
                out.add(("min_coverage", c["sector"], int(c["k"]), int(c["days"][0]), int(c["days"][-1])))
            elif c["type"] == "hold":
                out.add(("hold", c["vehicle"], c["sector"], int(c["until"])))
            elif c["type"] == "swap_ban":
                out.add(("swap_ban", int(c["until"]), round(float(c["soh_below"]), 2)))
        except Exception:
            out.add(("malformed",))
    return out


def norm_upd(up):
    out = set()
    for u in up or []:
        try:
            if u["type"] == "distance_increase":
                out.add(("dist", u["sector"], round(float(u["km"])), int(u["days"][0]), int(u["days"][-1])))
            elif u["type"] == "recovery_window_closed":
                out.add(("win", tuple(sorted(int(d) for d in u["days"]))))
        except Exception:
            out.add(("malformed",))
    return out


rows = []
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        s = r["summary"]
        if not any(k in s["policy"] for k in ("llm", "hyb")):
            continue
        if f.endswith("main_claude.jsonl") and s["policy"] == "claude:hyb":
            continue  # v1 ablation superseded by main_hyb_v2
        ep = Episode(Scenario(s["family"], s["seed"], DEG), DEG)
        for d in r["days"]:
            o = ep.obs()
            fl, up, cm = oracle_reading(o, ep)
            raw = d.get("raw") or {}
            tf, pf = norm_flags(fl), norm_flags(raw.get("risk_flags"))
            dd = o["day"]
            tc = {t for t in norm_comm(cm, dd) if in_force(t, dd)}
            pc = {t for t in norm_comm(raw.get("commitments"), dd) if in_force(t, dd)}
            tu = {t for t in norm_upd(up) if in_force(t, dd)}
            pu = {t for t in norm_upd(raw.get("info_updates")) if in_force(t, dd)}
            rows.append(dict(policy=s["policy"], family=s["family"], seed=s["seed"], day=o["day"],
                             flag_tp=len(tf & pf), flag_fp=len(pf - tf), flag_fn=len(tf - pf),
                             comm_tp=len(tc & pc), comm_fp=len(pc - tc), comm_fn=len(tc - pc),
                             upd_tp=len(tu & pu), upd_fp=len(pu - tu), upd_fn=len(tu - pu)))
            ep.step(d["plan"])
df_all = pd.DataFrame(rows)


def pr(frame):
    out = {}
    for p, x in frame.groupby("policy").sum(numeric_only=True).iterrows():
        out[p] = {}
        for k in ("flag", "comm", "upd"):
            tp, fp, fn = x[f"{k}_tp"], x[f"{k}_fp"], x[f"{k}_fn"]
            out[p][k] = dict(precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), tp=int(tp), fp=int(fp), fn=int(fn))
    return out


df = df_all[~df_all.family.isin(["field", "realtext"])]
res = pr(df)
res_field = pr(df_all[df_all.family == "field"])
res_real = pr(df_all[df_all.family == "realtext"])
res_field_nominal = pr(df_all[df_all.family == "nominal"])
gf = df.groupby(["policy", "family"]).sum(numeric_only=True)
fam = {f"{p}|{fm}": dict(comm_recall=x.comm_tp / max(1, x.comm_tp + x.comm_fn), flag_recall=x.flag_tp / max(1, x.flag_tp + x.flag_fn))
       for (p, fm), x in gf.iterrows()}
print(json.dumps(res, indent=1)); print(json.dumps(fam, indent=1))
print("FIELD", json.dumps(res_field, indent=1))
json.dump(dict(overall=res, by_family=fam, field=res_field, realtext=res_real, nominal=res_field_nominal), open(os.path.join(ROOT, "results", "reading_fidelity.json"), "w"), indent=1)
