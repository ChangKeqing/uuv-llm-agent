"""Risk verifier: accepts, rejects or asks to revise an LLM maintenance/tasking plan.

Checks, in order
  V1 schema           every live vehicle gets exactly one admissible action
  V2 evidence         every risk flag / information update cites an existing
                      message that supports it (vehicle id / numbers present)
                      and is not superseded by a later repair record
  V3 hard resources   crew capacity, spare stock, launch window, lost vehicles
  V4 chance constraint for every deployment, Hoeffding UCB of the Monte-Carlo
                      loss probability (belief + accepted claims) <= eps
  V5 availability     no deployment of a vehicle the planner itself flagged unusable
  V6 self-consistency today's plan satisfies the planner's own typed commitments
                      (operator instructions), unless the chance constraint forbids it
Accepted claims can only *tighten* the belief (Lemma 1 in the paper).
"""
from __future__ import annotations
import re
from sim import P, ACTIONS, SECTORS
from risk import Belief

MAINT = ("battery_swap", "seal_repair", "inspect")


def canon(text):
    """Format normalisation applied before evidence matching: vehicle-id aliases (UUV-03, veh 3, #3, v3),
    day formats (D5, day5) and distance formats (14KM, 14kms).  A no-op on the templated families."""
    t = re.sub(r"(?:\bUUV-?0?|\bveh\.?\s?|(?<![\w#])#)(\d+)\b", r"V\1", text, flags=re.I)
    t = re.sub(r"\bv(\d+)\b", r"V\1", t)
    t = re.sub(r"\b(?:day|d)\s?(\d+)\b", r"day \1", t, flags=re.I)
    t = re.sub(r"\b(\d+)\s?(?:km|kms)\b", r"\1 km", t, flags=re.I)
    return t


def check_evidence(claims, obs, kind):
    msgs = {m["id"]: dict(m, text=canon(m["text"])) for m in obs["all_messages"]}
    ok, bad = [], []
    for c in claims or []:
        ev = c.get("evidence") or []
        if isinstance(ev, str):
            ev = [ev]
        texts = [msgs[e] for e in ev if e in msgs]
        reason = None
        if not texts:
            reason = "cited message id not found"
        elif kind == "flag":
            vid = canon(str(c.get("vehicle")))
            c = dict(c, vehicle=vid)
            if c.get("type") not in ("seal_leak", "nav_fault", "other_unavailable"):
                reason = "unknown flag type"
            elif not any(re.search(rf"\b{vid}\b", m["text"]) for m in texts):
                reason = f"cited messages do not mention {vid}"
            else:
                last_ev = max(m["day"] for m in texts)
                fixed = [m for m in msgs.values() if m["day"] >= last_ev and re.search(rf"\b{vid}\b", m["text"])
                         and (("seal kit replaced" in m["text"] and c["type"] == "seal_leak"))
                         and m["id"] not in ev]
                if fixed:
                    reason = f"superseded by repair record {fixed[-1]['id']}"
        elif kind == "update":
            t = c.get("type")
            txt = " ".join(m["text"] for m in texts)
            if t == "distance_increase":
                km = c.get("km")
                if km is None or not re.search(rf"\b{int(round(float(km)))}\s*km", txt):
                    reason = "distance value not found in cited message"
                elif float(km) < 0:
                    reason = "loosening update not accepted"
            elif t == "recovery_window_closed":
                days = c.get("days") or []
                if not days or not all(re.search(rf"\bday {int(d)}\b", txt) for d in days):
                    reason = "day not found in cited message"
            else:
                reason = "unknown update type"
        (bad if reason else ok).append((c, reason))
    return [c for c, _ in ok], [(c, r) for c, r in bad]


def verify(out, obs, fleet_prior, rng):
    """Returns (verdict, issues, accepted_flags, accepted_updates, risk_report)."""
    issues = []
    vids = [v["id"] for v in obs["vehicles"] if v.get("status") != "LOST"]
    asg = (out or {}).get("assignments")
    if not isinstance(asg, dict):
        return "REJECT", ["V1: no 'assignments' object"], [], [], {}
    for vid in vids:
        if asg.get(vid) not in ACTIONS:
            issues.append(f"V1: {vid} has invalid or missing action {asg.get(vid)!r}")
    if issues:
        return "REJECT", issues, [], [], {}
    flags, bad_f = check_evidence(out.get("risk_flags"), obs, "flag")
    upds, bad_u = check_evidence(out.get("info_updates"), obs, "update")
    for c, r in bad_f + bad_u:
        issues.append(f"V2: claim {c} not accepted ({r}); it is ignored")
    nonfatal = list(issues)
    issues = []
    # V3 hard resources
    d = obs["day"]
    maint = [v for v in vids if asg[v] in MAINT]
    if len(maint) > P["crew_cap"]:
        issues.append(f"V3: {len(maint)} maintenance actions exceed crew capacity {P['crew_cap']}")
    for k, sp in (("battery_swap", "battery"), ("seal_repair", "seal")):
        n = sum(1 for v in vids if asg[v] == k)
        if n > obs["spares"][sp]:
            issues.append(f"V3: {n} x {k} but only {obs['spares'][sp]} {sp} spares")
    if not obs["launch_window_open"][d] and any(asg[v] in SECTORS for v in vids):
        issues.append("V3: launch window closed today; no deployments possible")
    # V4/V5
    bel = Belief(obs, fleet_prior, rng, flags=flags, updates=upds)
    report = {}
    for v in vids:
        s = asg[v]
        if s in SECTORS:
            p, ucb = bel.p_loss(v, s)
            report[v] = dict(sector=s, p=round(p, 4), ucb=round(ucb, 4))
            if ucb > P["eps"]:
                issues.append(f"V4: {v}->{s} loss probability {p:.3f} (UCB {ucb:.3f}) exceeds eps={P['eps']}")
            if v in bel.unavailable:
                issues.append(f"V5: {v} deployed although flagged unusable")
    # V6 self-consistency with own commitments
    for c in out.get("commitments") or []:
        try:
            if c["type"] == "min_coverage" and int(c["days"][0]) <= d <= int(c["days"][-1]):
                got = sum(1 for v in vids if asg[v] == c["sector"])
                feas = sum(1 for v in vids if v not in bel.unavailable and bel.p_loss(v, c["sector"])[1] <= P["eps"])
                if got < int(c["k"]) and feas >= int(c["k"]):
                    issues.append(f"V6: own commitment min_coverage {c['sector']}>={c['k']} not met today (assigned {got}, {feas} vehicles admissible)")
            elif c["type"] == "hold" and d <= int(c["until"]) and c.get("vehicle") in vids:
                v = c["vehicle"]
                if asg[v] != c["sector"] and bel.p_loss(v, c["sector"])[1] <= P["eps"] and obs["launch_window_open"][d]:
                    issues.append(f"V6: own commitment keeps {v} on sector {c['sector']} until day {c['until']}, but plan assigns {asg[v]}")
            elif c["type"] == "swap_ban" and d < int(c["until"]):
                for v in vids:
                    se = next(x.get("soh_est") for x in obs["vehicles"] if x["id"] == v)
                    if asg[v] == "battery_swap" and se is not None and se >= float(c["soh_below"]):
                        issues.append(f"V6: own commitment bans swaps above SOH {c['soh_below']}, but {v} (SOH {se}) is swapped")
        except (KeyError, ValueError, TypeError, IndexError):
            nonfatal.append(f"V6: malformed commitment {c} ignored")
    verdict = "ACCEPT" if not issues else "REVISE"
    return verdict, issues + nonfatal, flags, upds, report


def project(out, obs, fleet_prior, rng, flags, upds):
    """Safe fallback after the revision budget is exhausted: drop every infeasible element."""
    vids = [v["id"] for v in obs["vehicles"] if v.get("status") != "LOST"]
    asg = dict((out or {}).get("assignments") or {})
    asg = {v: (asg.get(v) if asg.get(v) in ACTIONS else "standby") for v in vids}
    bel = Belief(obs, fleet_prior, rng, flags=flags, updates=upds)
    d = obs["day"]
    crew = 0
    stock = dict(obs["spares"])
    for v in vids:
        a = asg[v]
        if a in MAINT:
            sp = {"battery_swap": "battery", "seal_repair": "seal"}.get(a)
            if crew >= P["crew_cap"] or (sp and stock[sp] <= 0):
                asg[v] = "standby"; continue
            crew += 1
            if sp:
                stock[sp] -= 1
        elif a in SECTORS:
            if (not obs["launch_window_open"][d]) or v in bel.unavailable or bel.p_loss(v, a)[1] > P["eps"]:
                asg[v] = "standby"
    return asg
