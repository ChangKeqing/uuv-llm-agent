"""Rolling-horizon MILP baseline (pure optimisation).

Uses only structured inputs plus, for the hybrid/oracle variants, *typed*
extractions (flags, updates, commitments). Chance constraints are imposed in
deterministic-equivalent form: a deployment is admissible only if the
Hoeffding upper bound of its loss probability (same estimator as the verifier)
is <= eps, conditional on the maintenance done earlier in the horizon.
"""
from __future__ import annotations
import pulp
from sim import P, SECTORS
from risk import cleared_posterior, DETECT

H = 99   # full remaining deployment horizon (v2; v1 used H=3)
INSPECT = True   # v3: inspection action with a value-of-information approximation
SHORTFALL = 3000.0


def solve(obs, bel, commitments=None, horizon=H, time_limit=20):
    commitments = commitments or []
    d0 = obs["day"]
    days = [t for t in range(d0, min(P["T"], d0 + horizon))]
    vids = bel.ids
    soh_est = {v["id"]: v.get("soh_est") for v in obs["vehicles"] if v.get("status") != "LOST"}
    C = P["cost"]
    pr = pulp.LpProblem("uuv", pulp.LpMinimize)
    X = {(i, s, t): pulp.LpVariable(f"x_{i}_{s}_{t}", cat="Binary") for i in vids for s in SECTORS for t in days}
    K = ("battery_swap", "seal_repair", "inspect") if INSPECT else ("battery_swap", "seal_repair")
    Mv = {(i, k, t): pulp.LpVariable(f"m_{i}_{k}_{t}", cat="Binary") for i in vids for k in K for t in days}
    Y = {(s, t): pulp.LpVariable(f"y_{s}_{t}", lowBound=0) for s in SECTORS for t in days}
    obj = []
    req = {(s, t): P["req"][s] for s in SECTORS for t in days}
    for c in commitments:
        if c["type"] == "min_coverage":
            for t in range(int(c["days"][0]), int(c["days"][-1]) + 1):
                if (c["sector"], t) in req:
                    req[(c["sector"], t)] = max(req[(c["sector"], t)], int(c["k"]))
    launch = {int(k): v for k, v in obs["launch_window_open"].items()}
    for i in vids:
        for t in days:
            pr += pulp.lpSum(X[i, s, t] for s in SECTORS) + pulp.lpSum(Mv[i, k, t] for k in K) <= 1
        for k in K:
            pr += pulp.lpSum(Mv[i, k, t] for t in days) <= 1
        for j, t in enumerate(days):
            Bc = pulp.lpSum(Mv[i, "battery_swap", tt] for tt in days[:j])
            Rc = pulp.lpSum(Mv[i, "seal_repair", tt] for tt in days[:j])
            Ic = pulp.lpSum(Mv[i, "inspect", tt] for tt in days[:j]) if INSPECT else 0
            q = bel.leak[i]
            qc = cleared_posterior(q)
            for s in SECTORS:
                if not launch.get(t, True) or i in bel.unavailable:
                    pr += X[i, s, t] == 0
                    continue
                # risk modes: (new pack?, sealed?) -> exact repair-aware admissibility and expected loss cost
                Z = {}
                for nb in (0, 1):
                    for sl in ((0, 1, 2) if INSPECT else (0, 1)):
                        # sl=2: inspected earlier and found clean (if a leak is found the plan is re-solved
                        # next morning with the structured finding; its expected repair is charged below)
                        p, ucb = bel.p_loss(i, s, t, new_pack=bool(nb), sealed=(sl == 1), extra_days=t - d0,
                                            leak=qc if sl == 2 else None)
                        z = pulp.LpVariable(f"z_{i}_{s}_{t}_{nb}{sl}", cat="Binary")
                        Z[(nb, sl)] = z
                        if ucb > P["eps"]:
                            pr += z == 0
                        obj.append((C["sortie"] + p * C["vehicle_loss"]) * z)
                pr += pulp.lpSum(Z.values()) == X[i, s, t]
                pr += Z[1, 0] + Z[1, 1] <= Bc
                pr += Z[0, 1] + Z[1, 1] <= Rc
                if INSPECT:
                    pr += Z[0, 2] + Z[1, 2] <= Ic
    for t in days:
        pr += pulp.lpSum(Mv[i, k, t] for i in vids for k in K) <= P["crew_cap"]
        for s in SECTORS:
            pr += Y[s, t] >= req[(s, t)] - pulp.lpSum(X[i, s, t] for i in vids)
            obj.append(SHORTFALL * Y[s, t])
    pr += pulp.lpSum(Mv[i, "battery_swap", t] for i in vids for t in days) <= obs["spares"]["battery"]
    exp_rep = {i: DETECT * bel.leak[i] for i in vids}   # expected follow-up repairs after an inspection
    pr += pulp.lpSum(Mv[i, "seal_repair", t] for i in vids for t in days) + \
        (pulp.lpSum(exp_rep[i] * Mv[i, "inspect", t] for i in vids for t in days) if INSPECT else 0) <= obs["spares"]["seal"]
    for i in vids:
        for t in days:
            obj.append((C["battery_swap"] + C["labour"]) * Mv[i, "battery_swap", t])
            obj.append((C["seal_repair"] + C["labour"]) * Mv[i, "seal_repair", t])
            if INSPECT:
                obj.append((C["inspect"] + C["labour"] + exp_rep[i] * (C["seal_repair"] + C["labour"])) * Mv[i, "inspect", t])
    # typed commitments from operator instructions
    for c in commitments:
        if c["type"] == "hold" and c.get("vehicle") in vids:
            i = c["vehicle"]
            for t in days:
                if t <= int(c["until"]):
                    for k in K:
                        pr += Mv[i, k, t] == 0
                    other = [s for s in SECTORS if s != c["sector"]]
                    for s in other:
                        pr += X[i, s, t] == 0
                    # deploy on its sector whenever admissible (soft, high weight)
                    obj.append(-2.0 * SHORTFALL * X[i, c["sector"], t])
        if c["type"] == "swap_ban":
            for i in vids:
                se = soh_est.get(i)
                if se is not None and se >= float(c["soh_below"]):
                    for t in days:
                        if t < int(c["until"]):
                            pr += Mv[i, "battery_swap", t] == 0
    pr += pulp.lpSum(obj)
    pr.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    plan = {}
    for i in vids:
        a = "standby"
        for s in SECTORS:
            if (X[i, s, d0].value() or 0) > 0.5:
                a = s
        for k in K:
            if (Mv[i, k, d0].value() or 0) > 0.5:
                a = k
        plan[i] = a
    return plan, pulp.LpStatus[pr.status]
