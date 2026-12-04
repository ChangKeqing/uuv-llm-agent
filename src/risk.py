"""Shared belief and sortie-risk model (used by the verifier, the MILP baseline,
and to give LLM planners the same structured risk estimates).

Belief over a vehicle's state is built only from the observation (never from
latent truth) plus, optionally, evidence-backed claims accepted by the verifier.
"""
from __future__ import annotations
import math
import numpy as np
from sim import P, sortie_energy_mean, Degradation

DRIFT_MEAN_PER_DAY = 0.001   # expected SOH fade per day of staleness (fleet average, NASA fit)
FLAG_POSTERIOR = 0.8         # leak posterior after an accepted evidence-backed leak claim
M_SAMPLES = 20000
BETA = 0.01                  # confidence level of the Hoeffding upper bound
HOEFF = math.sqrt(math.log(1 / BETA) / (2 * M_SAMPLES))


def _phi(z):
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2))) if np.ndim(z) else 0.5 * (1 + math.erf(z / math.sqrt(2)))


def phi(z):
    from scipy.special import ndtr
    return ndtr(z)


class FleetPrior:
    def __init__(self, deg: Degradation, rng):
        n = rng.uniform(*P["efc0_range"], size=M_SAMPLES)
        ab = rng.multivariate_normal(deg.mu, deg.cov, size=M_SAMPLES)
        a, b = np.exp(ab[:, 0]), np.clip(ab[:, 1], 0.6, 2.6)
        self.soh = np.clip(1 - a * n ** b, 0.05, 1)


def leak_posterior(hum, prior=None):
    prior = P["fault_prior"] if prior is None else prior
    (m0, s0), (m1, s1) = P["hum_ok"], P["hum_leak"]
    l0 = math.exp(-0.5 * ((hum - m0) / s0) ** 2) / s0
    l1 = math.exp(-0.5 * ((hum - m1) / s1) ** 2) / s1
    return prior * l1 / (prior * l1 + (1 - prior) * l0)


DETECT = 0.9                 # probability that an inspection finds an existing leak (simulator parameter)


def cleared_posterior(q):
    """Leak posterior after an inspection that found nothing."""
    return q * (1 - DETECT) / (1 - DETECT * q)


class Belief:
    """Per-day belief: SOH samples, leak posterior, availability, distances, recovery-fail prob."""

    def __init__(self, obs, fleet_prior: FleetPrior, rng, flags=None, updates=None):
        flags = flags or []
        updates = updates or []
        self.day = obs["day"]
        self.ids = [v["id"] for v in obs["vehicles"] if v.get("status") != "LOST"]
        self.soh = {}
        self.leak = {}
        self.unavailable = set()
        z = rng.standard_normal(M_SAMPLES)
        for v in obs["vehicles"]:
            if v.get("status") == "LOST":
                continue
            if v["soh_est"] is None:
                self.soh[v["id"]] = fleet_prior.soh
            else:
                age = v["soh_age_days"] or 0
                mu = v["soh_est"] - DRIFT_MEAN_PER_DAY * age
                sd = math.sqrt(P["soh_meas_sd"] ** 2 + (P["soh_drift_sd_per_day"] * age) ** 2)
                self.soh[v["id"]] = np.clip(mu + sd * z, 0.05, 1)
            self.leak[v["id"]] = leak_posterior(v["humidity_score"])
        for f in flags:
            if f["type"] == "seal_leak":
                self.leak[f["vehicle"]] = max(self.leak[f["vehicle"]], FLAG_POSTERIOR)
            else:  # nav_fault / other_unavailable
                self.unavailable.add(f["vehicle"])
        self.dist = {}
        self.p_rec = dict(obs["recovery_fail_prob_forecast"])
        for t in range(self.day, P["T"]):
            for s in ("A", "B"):
                self.dist[(t, s)] = obs["sector_distance_km_planned"][s]
        for u in updates:
            if u["type"] == "distance_increase":
                for t in range(u["days"][0], u["days"][-1] + 1):
                    if (t, u["sector"]) in self.dist:
                        self.dist[(t, u["sector"])] += float(u["km"])
            elif u["type"] == "recovery_window_closed":
                for t in u["days"]:
                    self.p_rec[t] = 1.0

    def p_loss(self, vid, sector, t=None, new_pack=False, sealed=False, extra_days=0, leak=None):
        """Point estimate and Hoeffding UCB of one-sortie loss probability."""
        t = self.day if t is None else t
        if new_pack:
            soh = np.full(64, 1.0)
        else:
            soh = self.soh[vid] - DRIFT_MEAN_PER_DAY * extra_days
        cap = np.clip(soh, 0.05, 1) * P["E0_kWh"]
        mu = sortie_energy_mean(self.dist.get((t, sector), P["dist_km"][sector]))
        pr = self.p_rec.get(t, 0.1)
        s = P["energy_sd"]
        p_e1 = 1 - phi(np.log(cap / mu) / s)
        cap2 = np.maximum(cap - P["loiter_kWh"], 1e-6)
        p_e2 = 1 - phi(np.log(cap2 / mu) / s)
        p_e = np.mean((1 - pr) * p_e1 + pr * p_e2)
        q = 0.0 if sealed else (self.leak[vid] if leak is None else leak)
        p = 1 - (1 - p_e) * (1 - q * P["p_flood"])
        return float(p), float(min(1.0, p + HOEFF))

    def apply_cmms(self, records, flown_since):
        """Structured CMMS inspection records (MILP-based arms): a finding raises the leak posterior,
        a clean result lowers it until the vehicle dives again; a failed DVL test makes it unavailable."""
        for r in records:
            i = r["vehicle"]
            if i not in self.leak:
                continue
            if not r["nav_ok"]:
                self.unavailable.add(i)
            if flown_since(i, r["day"]):
                continue
            if r["leak_found"]:
                self.leak[i] = max(self.leak[i], 0.95)
            else:
                self.leak[i] = cleared_posterior(self.leak[i])

    def table(self):
        """Structured risk summary offered to every planner (rounded)."""
        out = {}
        for vid in self.ids:
            out[vid] = {s: round(self.p_loss(vid, s)[0], 3) for s in ("A", "B")}
            out[vid]["leak_posterior"] = round(self.leak[vid], 3)
        return out
