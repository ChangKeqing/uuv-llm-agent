"""Experiment driver.  python run.py --policies milp,oracle --families nominal,stale --seeds 0-9 --out results/x.jsonl"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sim import Scenario, Episode, Degradation, P
from risk import FleetPrior
import agents
from llm import CallLog, Claude, LocalLlama

ROOT = os.path.join(os.path.dirname(__file__), "..")
DEG = Degradation(os.path.join(ROOT, "data", "battery_fit.json"))
FP = FleetPrior(DEG, np.random.default_rng(12345))
FAMILIES = ["nominal", "stale", "unseen", "ambiguous"]


def make_policy(name, seed, clients):
    if name == "milp":
        return agents.MILPPolicy(FP, seed)
    if name == "oracle":
        return agents.OraclePolicy(FP, seed)
    model, kind = name.split(":") if ":" in name else (None, name)
    cl = clients[model]
    if kind == "llm":
        return agents.LLMPolicy(FP, seed, cl, verify=False)
    if kind == "llmv":
        return agents.LLMPolicy(FP, seed, cl, verify=True)
    if kind == "hyb":
        return agents.HybridPolicy(FP, seed, cl)
    raise ValueError(name)


def run_episode(pname, fam, seed, clients, rep=0):
    scen = Scenario(fam, seed, DEG)
    ep = Episode(scen, DEG)
    ep.tag = f"{fam}|s{seed}|rep{rep}"
    pol = make_policy(pname, seed, clients)
    days = []
    while not ep.done():
        o = ep.obs()
        plan, meta = pol.act(o, ep)
        rec = ep.step(plan, meta)
        days.append(dict(day=rec["day"], plan=plan, events=rec["events"], cov_A=rec["cov_A"], cov_B=rec["cov_B"],
                         meta={k: v for k, v in meta.items() if k != "raw"}, raw=meta.get("raw")))
    s = ep.summary()
    lat = [d["meta"].get("latency", 0) for d in days]
    calls = sum(d["meta"].get("llm_calls", 0) for d in days)
    first = [d["meta"]["verdicts"][0] for d in days if d["meta"].get("verdicts")]
    s.update(policy=pname, family=fam, seed=seed, rep=rep, mean_latency_s=float(np.mean(lat)),
             max_latency_s=float(np.max(lat)), llm_calls=calls,
             verifier_first_reject_rate=(sum(v != "ACCEPT" for v in first) / len(first)) if first else None,
             projected_days=sum(1 for d in days if d["meta"].get("final") == "projected"),
             parse_fail=sum(d["meta"].get("parse_fail", 0) for d in days),
             llm_cost=sum(d["meta"].get("cost", 0) for d in days))
    return s, days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--budget", type=float, default=90.0)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds), int(a.seeds))
    seeds = list(range(lo, hi + 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    clog = CallLog(a.out.replace(".jsonl", "_calls.jsonl"))
    clients = {}
    pols = a.policies.split(",")
    if any(p.startswith("claude:") for p in pols):
        clients["claude"] = Claude(log=clog)
    if any(p.startswith("qwen:") for p in pols):
        clients["qwen"] = LocalLlama(log=clog, meta=dict(gguf_sha256=open("/home/claude/dl/qwen.sha").read().split()[0],
                                                         llama_cpp_commit=open("/home/claude/dl/llama_commit.txt").read().split()[0]))
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)["summary"]
            done.add((r["policy"], r["family"], r["seed"], r["rep"]))
    jobs = [(p, f, s, r) for r in range(a.reps) for s in seeds for f in a.families.split(",") for p in pols
            if (p, f, s, r) not in done]
    print(f"{len(jobs)} episodes to run", flush=True)

    def job(j):
        p, f, s, r = j
        if "claude" in clients and clients["claude"].spent > a.budget:
            return None
        t = time.time()
        summ, days = run_episode(p, f, s, clients, r)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(dict(summary=summ, days=days)) + "\n")
        spent = clients["claude"].spent if "claude" in clients else 0
        print(f"{p:14s} {f:9s} s{s} r{r} comp={summ['task_completion']:.3f} viol={summ['risk_violation_rate']:.3f} "
              f"loss={summ['losses']} cost={summ['support_cost']:.0f} instr={summ['instr_violation_rate']:.2f} "
              f"lat={summ['mean_latency_s']:.1f}s rej={summ['verifier_first_reject_rate']} "
              f"[{time.time()-t:.0f}s, spent ${spent:.2f}]", flush=True)
        return summ

    if a.workers > 1:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(job, jobs))
    else:
        for j in jobs:
            job(j)


if __name__ == "__main__":
    main()
