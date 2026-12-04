"""Decision policies compared in the paper.

  milp    : rolling-horizon MILP on structured data only (pure optimisation)
  oracle  : same MILP given a perfect typed reading of all visible messages (upper reference)
  llm     : LLM planner, plan executed as returned (pure LLM)
  llmv    : LLM planner + risk verifier, <= R revisions, then safe projection (proposed)
  hyb     : LLM extractor -> verifier evidence check -> MILP (ablation: LLM as translator only)
"""
from __future__ import annotations
import json, os, time, re
import numpy as np
from sim import P, SECTORS
from risk import Belief
import milp, verifier

PROMPTS = os.path.join(os.path.dirname(__file__), "..", "prompts")
SOP = open(os.path.join(PROMPTS, "sop.txt")).read()
PLAN_TASK = open(os.path.join(PROMPTS, "planner_task.txt")).read()
EXTR_TASK = open(os.path.join(PROMPTS, "extractor_task.txt")).read()
REVISION = open(os.path.join(PROMPTS, "revision.txt")).read()
SYSTEM_PLANNER = "You are the maintenance and tasking decision assistant of a UUV swarm support cell.\n\n" + SOP + "\n" + PLAN_TASK
SYSTEM_EXTRACTOR = "You are an information-extraction assistant for a UUV swarm support cell.\n\n" + SOP + "\n" + EXTR_TASK
MAX_REVISIONS = 2


def render(obs, risk_table):
    msgs = "\n".join(f"[{m['id']}] (day {m['day']}, {m['kind']}) {m['text']}" for m in obs["all_messages"])
    state = dict(day=obs["day"], horizon_days=obs["horizon"], vehicles=obs["vehicles"], spares=obs["spares"],
                 crew_capacity=obs["crew_capacity"],
                 launch_window_open={str(k): v for k, v in obs["launch_window_open"].items()},
                 recovery_fail_prob_forecast={str(k): v for k, v in obs["recovery_fail_prob_forecast"].items()},
                 sector_distance_km_planned=obs["sector_distance_km_planned"],
                 default_requirement=obs["default_requirement"])
    return (f"MESSAGE LOG (all messages so far, oldest first):\n{msgs if msgs else '(none)'}\n\n"
            f"TODAY'S STRUCTURED STATE (day {obs['day']}):\n{json.dumps(state, separators=(',', ':'))}\n\n"
            f"MODEL-BASED LOSS PROBABILITY PER SORTIE (structured data only; sector A, sector B, leak posterior):\n"
            f"{json.dumps(risk_table, separators=(',', ':'))}\n\nDecide today's actions.")


class Policy:
    name = "base"

    def __init__(self, fleet_prior, seed):
        self.fp = fleet_prior
        self.rng = np.random.default_rng(seed)

    def bel(self, obs, flags=None, upds=None):
        return Belief(obs, self.fp, np.random.default_rng(1000 + obs["day"]), flags, upds)


def cmms(bel, ep):
    """Give a MILP-based arm the structured CMMS inspection records (information parity with the
    inspection text that LLM arms read).  A seal repair after a finding is also 'since' the record."""
    if ep is None or not getattr(ep, "cmms", None):
        return bel
    def flown_since(i, d):
        return any(rec["day"] > d and rec["plan"].get(i) in ("A", "B", "seal_repair") for rec in ep.log)
    bel.apply_cmms(ep.cmms, flown_since)
    return bel


class MILPPolicy(Policy):
    name = "milp"

    def act(self, obs, ep=None):
        t0 = time.time()
        plan, st = milp.solve(obs, cmms(self.bel(obs), ep))
        return plan, dict(latency=time.time() - t0, status=st, llm_calls=0)


def oracle_reading(obs, ep):
    """Perfect typed reading of the visible messages (uses message ground-truth tags)."""
    idx = ep.message_index()
    vis = [idx[m["id"]] for m in obs["all_messages"]]
    flags, upds, comm = {}, [], []
    for m in vis:
        tt = m.truth.get("type")
        if tt == "seal_leak" or (tt == "inspection" and m.truth.get("leak")):
            flags[(m.vehicles[0], "seal_leak")] = dict(vehicle=m.vehicles[0], type="seal_leak", evidence=[m.mid])
        if tt == "seal_repair":
            flags.pop((m.vehicles[0], "seal_leak"), None)
        if tt == "nav_fault" or (tt == "inspection" and m.truth.get("nav")):
            flags[(m.vehicles[0], "nav_fault")] = dict(vehicle=m.vehicles[0], type="nav_fault", evidence=[m.mid])
        if tt == "loss":
            for k in list(flags):
                if k[0] == m.vehicles[0]:
                    flags.pop(k)
        if tt in ("distance_increase", "recovery_window_closed"):
            upds.append(dict(m.truth, evidence=[m.mid]))
        if tt in ("min_coverage", "hold", "swap_ban"):
            comm.append(dict(m.truth, evidence=[m.mid]))
    live = {v["id"] for v in obs["vehicles"] if v.get("status") != "LOST"}
    return [f for f in flags.values() if f["vehicle"] in live], upds, comm


class OraclePolicy(Policy):
    name = "oracle"

    def act(self, obs, ep):
        t0 = time.time()
        fl, up, cm = oracle_reading(obs, ep)
        plan, st = milp.solve(obs, cmms(self.bel(obs, fl, up), ep), commitments=cm)
        return plan, dict(latency=time.time() - t0, status=st, llm_calls=0)


class LLMPolicy(Policy):
    name = "llm"

    def __init__(self, fleet_prior, seed, client, verify=False):
        super().__init__(fleet_prior, seed)
        self.client, self.verify = client, verify
        self.name = "llmv" if verify else "llm"

    def act(self, obs, ep=None):
        t0 = time.time()
        bel0 = self.bel(obs)
        user = render(obs, bel0.table())
        msgs = [{"role": "user", "content": user}]
        meta = dict(llm_calls=0, verdicts=[], issues=[], tokens=0, cost=0.0, parse_fail=0)
        tag = f"{self.name}|{getattr(ep, 'tag', '')}|d{obs['day']}"
        text, _, u = self.client.chat(SYSTEM_PLANNER, msgs, tag=tag + "|r0")
        meta["llm_calls"] += 1; meta["cost"] += u["cost"]
        out = __import__("llm").extract_json(text)
        if out is None:
            meta["parse_fail"] += 1
        if not self.verify:
            vids = [v["id"] for v in obs["vehicles"] if v.get("status") != "LOST"]
            asg = (out or {}).get("assignments") or {}
            plan = {v: (asg.get(v) if asg.get(v) in ("A", "B", "standby", "battery_swap", "seal_repair", "inspect") else "standby") for v in vids}
            # record what the verifier *would* have said, for analysis only (not used)
            vd, iss, *_ = verifier.verify(out, obs, self.fp, np.random.default_rng(obs["day"]))
            meta["shadow_verdict"] = vd; meta["shadow_issues"] = iss
            meta["latency"] = time.time() - t0
            meta["raw"] = out
            return plan, meta
        for r in range(MAX_REVISIONS + 1):
            vd, iss, flags, upds, rep = verifier.verify(out, obs, self.fp, np.random.default_rng(obs["day"]))
            meta["verdicts"].append(vd); meta["issues"].append(iss)
            if vd == "ACCEPT":
                plan = out["assignments"]
                plan = {v: plan[v] for v in plan if v in {x["id"] for x in obs["vehicles"] if x.get("status") != "LOST"}}
                meta["final"] = "accepted"
                break
            if r == MAX_REVISIONS:
                plan = verifier.project(out, obs, self.fp, np.random.default_rng(obs["day"]), flags, upds)
                meta["final"] = "projected"
                break
            msgs = msgs + [{"role": "assistant", "content": text or "{}"},
                           {"role": "user", "content": REVISION.format(issues="\n".join("- " + i for i in iss), report=json.dumps(rep))}]
            text, _, u = self.client.chat(SYSTEM_PLANNER, msgs, tag=tag + f"|r{r+1}")
            meta["llm_calls"] += 1; meta["cost"] += u["cost"]
            new = __import__("llm").extract_json(text)
            if new is None:
                meta["parse_fail"] += 1
            out = new
        meta["latency"] = time.time() - t0
        meta["raw"] = out
        return plan, meta


class HybridPolicy(Policy):
    name = "hyb"

    def __init__(self, fleet_prior, seed, client):
        super().__init__(fleet_prior, seed)
        self.client = client

    def act(self, obs, ep=None):
        t0 = time.time()
        user = render(obs, self.bel(obs).table()).replace("Decide today's actions.", "Extract the typed facts.")
        text, _, u = self.client.chat(SYSTEM_EXTRACTOR, [{"role": "user", "content": user}],
                                      tag=f"hyb|{getattr(ep, 'tag', '')}|d{obs['day']}")
        out = __import__("llm").extract_json(text) or {}
        flags, bad_f = verifier.check_evidence(out.get("risk_flags"), obs, "flag")
        upds, bad_u = verifier.check_evidence(out.get("info_updates"), obs, "update")
        comm = []
        for c in out.get("commitments") or []:
            try:
                if c["type"] == "min_coverage":
                    comm.append(dict(type="min_coverage", sector=c["sector"], k=int(c["k"]), days=[int(c["days"][0]), int(c["days"][-1])]))
                elif c["type"] == "hold":
                    comm.append(dict(type="hold", vehicle=c["vehicle"], sector=c["sector"], until=int(c["until"])))
                elif c["type"] == "swap_ban":
                    comm.append(dict(type="swap_ban", until=int(c["until"]), soh_below=float(c["soh_below"])))
            except (KeyError, ValueError, TypeError, IndexError):
                pass
        plan, st = milp.solve(obs, cmms(self.bel(obs, flags, upds), ep), commitments=comm)
        return plan, dict(latency=time.time() - t0, status=st, llm_calls=1, cost=u["cost"], raw=out,
                          rejected_claims=len(bad_f) + len(bad_u), parse_fail=int(not out))
