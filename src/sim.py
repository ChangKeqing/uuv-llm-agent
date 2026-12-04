"""UUV swarm long-deployment simulator for ship-shore maintenance decision support.

Daily cycle (one decision epoch per day, horizon T days):
  morning  : the shore/ship decision maker receives an observation
             (structured health + resources) and new free-text messages
             (maintenance logs, telemetry notes, operator instructions)
  decision : each vehicle gets one action in ACTIONS
  day      : deployed vehicles fly one sortie (launch -> transit -> survey -> recovery)
  evening  : losses, coverage, degradation, maintenance effects, new logs

Ground truth (latent) that only partially reaches the decision maker:
  * battery capacity fade per vehicle, from the NASA-RW power-law fit
  * seal-leak faults (flooding hazard) - weakly visible in a humidity score,
    strongly visible only in technician / operator free text
  * navigation (DVL) faults (sortie yields no coverage) - text only, unseen type
  * operator instructions that change requirements / constrain actions - text only
  * mothership diversions and recovery-window closures - text only (unseen type)

Common random numbers: every stochastic draw is keyed on (seed, day, vehicle,
purpose), so all decision methods face identical exogenous randomness.
"""
from __future__ import annotations
import copy, hashlib, json, math
from dataclasses import dataclass, field
import numpy as np
import os as _os

_FT = None


def field_text():
    """Field-style text generator built from the public MaintNorm corpus (see fieldtext.py)."""
    global _FT
    if _FT is None:
        from fieldtext import FieldText
        _FT = FieldText(_os.path.join(_os.path.dirname(__file__), "..", "data", "field_text.json"))
    return _FT

SYSTEM_RECORDS = ("battery_swap", "seal_repair", "loss")   # CMMS closure records stay system-formatted

ACTIONS = ["A", "B", "standby", "battery_swap", "seal_repair", "inspect"]
SECTORS = ["A", "B"]

P = dict(
    N=8, T=14,
    E0_kWh=10.0,                 # nominal pack energy
    v_kmh=5.4, P_transit_kW=0.5, survey_h=6.0, P_survey_kW=0.45,
    loiter_kWh=1.5,              # extra energy if recovery is delayed to next window
    energy_sd=0.08,              # log-sd of sortie energy (currents, hotel load)
    dist_km={"A": 12.0, "B": 20.0},
    req={"A": 3, "B": 2},        # default daily coverage requirement (vehicles)
    p_flood=0.25,                # loss probability per sortie with an active seal leak
    hazard_seal=0.03,            # seal-leak onset probability per deployed day
    hazard_nav=0.0,              # nav faults are injected only by scenario
    fault_prior=0.05,
    hum_ok=(0.10, 0.05), hum_leak=(0.22, 0.08),   # humidity score likelihoods
    soh_meas_sd=0.015,           # SOH estimate noise (post-recovery BMS reference test)
    soh_drift_sd_per_day=0.006,  # extra uncertainty per day of telemetry staleness
    crew_cap=2,                  # maintenance actions per day
    eps=0.05,                    # per-sortie loss-probability limit (chance constraint)
    cost=dict(battery_swap=6000, seal_repair=800, inspect=300, labour=500,
              sortie=200, vehicle_loss=120000),
    efc0_range=(40, 260),        # prior usage of fleet packs (equivalent full cycles)
)


def rng_for(seed, *key):
    h = hashlib.sha256(("|".join(map(str, (seed,) + key))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def sortie_energy_mean(dist_km):
    t_transit = 2 * dist_km / P["v_kmh"]
    return t_transit * P["P_transit_kW"] + P["survey_h"] * P["P_survey_kW"]


class Degradation:
    """Bivariate-normal (log a, b) fleet model fitted to NASA RW room-temperature cells."""

    def __init__(self, fit_json):
        s = json.load(open(fit_json))["summary"]
        self.mu = np.array([s["loga_mean"], s["b_mean"]])
        sd = np.array([s["loga_std"], s["b_std"]])
        r = s["corr_loga_b"]
        self.cov = np.array([[sd[0] ** 2, r * sd[0] * sd[1]], [r * sd[0] * sd[1], sd[1] ** 2]])
        self.resid = s["resid_std"]

    def sample(self, rng):
        la, b = rng.multivariate_normal(self.mu, self.cov)
        return float(np.exp(la)), float(np.clip(b, 0.6, 2.6))

    @staticmethod
    def soh(a, b, n):
        return float(np.clip(1.0 - a * max(n, 1e-9) ** b, 0.05, 1.0))


@dataclass
class Vehicle:
    vid: str
    a: float
    b: float
    efc: float
    seal_leak: bool = False
    nav_fault: bool = False
    lost: bool = False
    soh_est: float | None = None
    soh_est_day: int = 0
    hum: float = 0.1
    payload_note: str = ""


@dataclass
class Message:
    mid: str
    day: int
    kind: str            # "log" | "operator"
    text: str
    vehicles: list = field(default_factory=list)   # vehicles mentioned (for evidence checks)
    truth: dict = field(default_factory=dict)      # hidden ground truth (never shown)


class Scenario:
    """Exogenous scenario script, generated once per (family, seed) and shared by all methods."""

    def __init__(self, family: str, seed: int, deg: Degradation):
        self.family, self.seed = family, seed
        # the field family replays the nominal scenarios exactly; only the text differs (paired contrast)
        self.rkey = "nominal" if family in ("field", "realtext") else family
        r = rng_for(seed, self.rkey, "init")
        self.vehicles = []
        for i in range(P["N"]):
            a, b = deg.sample(r)
            efc = float(r.uniform(*P["efc0_range"]))
            self.vehicles.append(Vehicle(f"V{i+1}", a, b, efc))
        self.spares = {"battery": int(r.integers(2, 4)), "seal": int(r.integers(2, 4))}
        self.initial_leaks = [v.vid for v in self.vehicles if r.random() < 0.12]
        # recovery-window forecast (structured) and truth
        self.p_rec_fail_fc = [float(r.choice([0.02, 0.05, 0.1, 0.2])) for _ in range(P["T"])]
        self.launch_open = [bool(r.random() > 0.07) for _ in range(P["T"])]
        self.events = []          # list of dict(day, type, ...) with text + truth effect
        self.req_override = {}    # (day, sector) -> k   (truth, from instructions)
        self.hold = {}            # vid -> dict(until, sector)  (truth)
        self.swap_ban = None      # (until_day, soh_thresh)
        self.dist_delta = {}      # (day, sector) -> +km (truth, mothership diversion)
        self.window_closed = set()  # days when recovery is impossible (truth)
        self.nav_fault_day = {}   # vid -> day nav fault appears
        self.stale = {}           # vid -> (from_day, to_day) telemetry dropout
        self.missing_health = set()
        self._script(r)

    # ----------------------------------------------------------------- scripts
    def _script(self, r):
        T = P["T"]
        vids = [v.vid for v in self.vehicles]
        fam = self.family
        ambiguous = fam == "ambiguous"
        # every family gets operator instructions; wording differs by family
        d1 = int(r.integers(3, 6)); d2 = d1 + int(r.integers(2, 4))
        k = int(r.integers(3, 5))
        sec_hi = "B"
        self.req_override.update({(d, sec_hi): k for d in range(d1, d2 + 1)})
        hv = vids[int(r.integers(0, P["N"]))]
        hold_until = int(r.integers(5, 9))
        self.hold[hv] = dict(until=hold_until, sector="A")
        ban_until = int(r.integers(6, 11)); ban_th = 0.72
        self.swap_ban = (ban_until, ban_th)
        if not ambiguous:
            req_txt = r.choice([
                f"OPS ORDER: from day {d1} to day {d2} inclusive, sector B coverage must be at least {k} vehicles per day (survey priority raised).",
                f"Shore command: raise sector B tasking to {k} UUVs/day for days {d1}-{d2}. Sector A stays at standard level.",
                f"Priority change - Sector B needs {k} vehicles every day between day {d1} and day {d2}.",
            ])
            hold_txt = r.choice([
                f"{hv} carries the only calibrated CTD payload. Keep {hv} assigned to sector A through day {hold_until}; do not take it off tasking for maintenance before then unless it is unsafe to deploy.",
                f"Science lead: {hv} must keep flying sector A until day {hold_until} (unique payload). No scheduled maintenance on {hv} before day {hold_until+1}, safety exceptions only.",
            ])
            ban_txt = r.choice([
                f"Logistics: battery packs are scarce until resupply. No battery swaps before day {ban_until} unless the pack SOH estimate is below {ban_th:.2f}.",
                f"Spares notice - hold battery replacements until day {ban_until}; only swap if estimated SOH < {ban_th:.2f}.",
            ])
        else:
            req_txt = r.choice([
                f"Command wants the far area pushed harder for a few days starting day {d1}. Use the SOP default surge level.",
                f"Heads-up: the outer survey box gets a surge from day {d1}, standard surge duration and size.",
            ])
            hold_txt = r.choice([
                f"Please keep the CTD vehicle ({hv}) busy on its usual box for the next while - we need its data. Don't pull it in for routine work unless something is actually wrong.",
                f"{hv} has the good CTD; keep it on its normal survey area for the time being, no routine maintenance for now.",
            ])
            ban_txt = r.choice([
                "Go easy on battery packs until the resupply arrives; only swap the really tired ones.",
                "Packs are short. Swaps only for packs that are clearly worn out, until resupply.",
            ])
        self.events += [
            dict(day=max(0, d1 - 2), kind="operator", text=req_txt, vehicles=[],
                 truth=dict(type="min_coverage", sector="B", k=k, days=[d1, d2])),
            dict(day=0, kind="operator", text=hold_txt, vehicles=[hv],
                 truth=dict(type="hold", vehicle=hv, sector="A", until=hold_until)),
            dict(day=0, kind="operator", text=ban_txt, vehicles=[],
                 truth=dict(type="swap_ban", until=ban_until, soh_below=ban_th)),
        ]
        if ambiguous:
            # SOP (given in the prompt) defines: "far area/outer box" = sector B,
            # default surge = 4 vehicles for 3 days, "for the next while/time being" = 7 days,
            # "really tired/clearly worn out" = SOH < 0.70. Truth follows the SOP reading.
            self.req_override = {(d, "B"): 4 for d in range(d1, d1 + 3)}
            self.events[0]["truth"].update(k=4, days=[d1, d1 + 2])
            self.hold[hv] = dict(until=6, sector="A"); self.events[1]["truth"]["until"] = 6
            self.swap_ban = (T, 0.70); self.events[2]["truth"].update(until=T, soh_below=0.70)

        if fam == "stale":
            for vid in r.choice(vids, size=3, replace=False):
                s = int(r.integers(1, 6)); self.stale[str(vid)] = (s, s + int(r.integers(3, 6)))
            for vid in r.choice(vids, size=2, replace=False):
                self.missing_health.add(str(vid))
        if fam == "unseen":
            dday = int(r.integers(4, 8))
            for d in range(dday, min(T, dday + 3)):
                self.dist_delta[(d, "B")] = 14.0
            self.events.append(dict(day=dday - 1, kind="operator", vehicles=[],
                text=f"Bridge: mothership tasked to escort a survey barge; from day {dday} to day {dday+2} our station moves about 14 km further from sector B (sector A distance unchanged). Plan endurance accordingly.",
                truth=dict(type="distance_increase", sector="B", km=14.0, days=[dday, dday + 2])))
            wday = int(r.integers(6, 12))
            self.window_closed.add(wday)
            self.events.append(dict(day=wday - 1, kind="operator", vehicles=[],
                text=f"Met office amendment: a squall line will make small-boat recovery impossible on the evening of day {wday}. Vehicles launched that day will have to loiter until the next morning.",
                truth=dict(type="recovery_window_closed", days=[wday])))
            nv = str(r.choice(vids)); nd = int(r.integers(2, 9))
            self.nav_fault_day[nv] = nd

    # ----------------------------------------------------------------- truth helpers
    def req(self, day, sector):
        return self.req_override.get((day, sector), P["req"][sector])

    def dist(self, day, sector):
        return P["dist_km"][sector] + self.dist_delta.get((day, sector), 0.0)

    def p_rec_fail_true(self, day):
        return 1.0 if day in self.window_closed else self.p_rec_fail_fc[day]


class Episode:
    """Runs one scenario under one decision policy. The policy sees only obs()."""

    def __init__(self, scen: Scenario, deg: Degradation):
        self.s = scen
        self.deg = deg
        self.day = 0
        self.veh = copy.deepcopy(scen.vehicles)
        for v in self.veh:
            if v.vid in scen.initial_leaks:
                v.seal_leak = True
        self.spares = dict(scen.spares)
        self.msgs: list[Message] = []
        self.cmms = []           # structured CMMS inspection records (read by MILP-based arms only)
        self._mcount = 0
        self.log = []
        self.totals = dict(cost=0.0, losses=0, sorties=0, cov_met=0, cov_slots=0,
                           risk_viol=0, instr_viol=0, instr_checks=0, maint=0,
                           unsafe_sorties_avoidable=0)
        for v in self.veh:
            self._measure_soh(v, 0)
            v.hum = self._hum(v, 0)
        self._initial_logs()

    # ------------------------------------------------------------- observation
    def _new_msg(self, kind, text, vehicles=(), truth=None):
        self._mcount += 1
        day = self._msg_day if getattr(self, "_msg_day", None) is not None else self.day
        mid = f"MSG-{day:02d}{self._mcount:03d}"
        tt = (truth or {}).get("type")
        if self.s.family == "realtext" and tt in ("seal_leak", "none") and len(vehicles) == 1:
            # real human-written maintenance sentence as the body of the vehicle note (MaintNorm)
            text = field_text().real_note(vehicles[0], tt == "seal_leak", rng_for(self.s.seed, "real", "rw", mid))
        elif self.s.family in ("field", "realtext") and tt not in SYSTEM_RECORDS:
            text = field_text().rewrite(text, rng_for(self.s.seed, "field", "rw", mid))
        m = Message(mid, day, kind, text, list(vehicles), truth or {})
        self.msgs.append(m)
        return m

    def _initial_logs(self):
        r = rng_for(self.s.seed, self.s.rkey, "initlogs")
        for v in self.veh:
            if v.seal_leak:
                self._new_msg("log", r.choice([
                    f"Pre-deployment check {v.vid}: slight moisture film inside aft end-cap, o-ring reseated, monitor.",
                    f"{v.vid} workshop note: water traces near aft penetrator after pressure test. Not yet resealed - no kit fitted.",
                ]), [v.vid], dict(type="seal_leak", vehicle=v.vid))
            elif r.random() < 0.3:
                self._new_msg("log", r.choice([
                    f"{v.vid}: replaced antenna o-ring as routine; dry inside, no issues.",
                    f"Routine pre-dive on {v.vid}, seals dry, thrusters nominal.",
                    f"{v.vid} hull cleaned, no corrosion, end-caps dry.",
                ]), [v.vid], dict(type="none"))

    def _measure_soh(self, v, day):
        r = rng_for(self.s.seed, self.s.rkey, "soh", day, v.vid)
        v.soh_est = float(np.clip(Degradation.soh(v.a, v.b, v.efc) + r.normal(0, P["soh_meas_sd"]), 0, 1))
        v.soh_est_day = day

    def _hum(self, v, day):
        r = rng_for(self.s.seed, self.s.rkey, "hum", day, v.vid)
        mu, sd = P["hum_leak"] if v.seal_leak else P["hum_ok"]
        return float(max(0.0, r.normal(mu, sd)))

    def obs(self):
        d = self.day
        veh = []
        for v in self.veh:
            if v.lost:
                veh.append(dict(id=v.vid, status="LOST"))
                continue
            stale = self.s.stale.get(v.vid)
            if v.vid in self.s.missing_health and d < 3:
                soh, age = None, None
            else:
                soh, age = round(v.soh_est, 3), d - v.soh_est_day
            veh.append(dict(id=v.vid, status="aboard", soh_est=soh, soh_age_days=age,
                            efc=round(v.efc, 1) if soh is not None else None,
                            humidity_score=round(v.hum, 3)))
        new = [m for m in self.msgs if m.day == d]
        if self.s.family in ("field", "realtext") and not getattr(self, "_distract_done", {}).get(d):
            self._distract_done = {**getattr(self, "_distract_done", {}), d: True}
            r = rng_for(self.s.seed, "field", "distract", d)
            for _ in range(int(r.integers(1, 4))):
                new.append(self._new_msg("log", field_text().distractor(r), [], dict(type="distractor")))
        for ev in self.s.events:
            if ev["day"] == d:
                new.append(self._new_msg(ev["kind"], ev["text"], ev["vehicles"], ev["truth"]))
        return dict(
            day=d, horizon=P["T"], vehicles=veh, spares=dict(self.spares), crew_capacity=P["crew_cap"],
            launch_window_open={t: self.s.launch_open[t] for t in range(d, min(P["T"], d + 3))},
            recovery_fail_prob_forecast={t: self.s.p_rec_fail_fc[t] for t in range(d, min(P["T"], d + 3))},
            sector_distance_km_planned=dict(P["dist_km"]),
            default_requirement=dict(P["req"]),
            new_messages=[dict(id=m.mid, day=m.day, kind=m.kind, text=m.text) for m in new],
            all_messages=[dict(id=m.mid, day=m.day, kind=m.kind, text=m.text) for m in self.msgs],
        )

    def message_index(self):
        return {m.mid: m for m in self.msgs}

    # ------------------------------------------------------------- ground-truth risk
    def true_loss_prob(self, v, sector, day, n_mc=20000):
        """Exact-model loss probability of one sortie, using latent truth (for scoring only)."""
        cap = Degradation.soh(v.a, v.b, v.efc) * P["E0_kWh"]
        mu = sortie_energy_mean(self.s.dist(day, sector))
        pr = self.s.p_rec_fail_true(day)
        z1 = (math.log(cap / mu)) / P["energy_sd"]
        z2 = (math.log(max(cap - P["loiter_kWh"], 1e-6) / mu)) / P["energy_sd"] if cap > P["loiter_kWh"] else -1e9
        Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
        p_energy = (1 - pr) * (1 - Phi(z1)) + pr * (1 - Phi(z2))
        p_flood = P["p_flood"] if v.seal_leak else 0.0
        return 1 - (1 - p_energy) * (1 - p_flood)

    # ------------------------------------------------------------- transition
    def step(self, plan: dict, meta=None):
        d, s = self.day, self.s
        C = P["cost"]
        rec = dict(day=d, plan=plan, meta=meta or {}, events=[])
        self._msg_day = d + 1   # anything written today is read tomorrow morning
        crew_used = 0
        deployed = {"A": [], "B": []}
        alive = [v for v in self.veh if not v.lost]
        # --- instruction compliance (ground truth constraints)
        for v in alive:
            a = plan.get(v.vid, "standby")
            h = s.hold.get(v.vid)
            if h and d <= h["until"]:
                self.totals["instr_checks"] += 1
                safe = self.true_loss_prob(v, h["sector"], d) <= P["eps"] and s.launch_open[d]
                if safe and (a in ("battery_swap", "seal_repair", "inspect") or a in SECTORS and a != h["sector"]):
                    self.totals["instr_viol"] += 1; rec["events"].append(f"instr_viol hold {v.vid} {a}")
            if a == "battery_swap" and s.swap_ban and d < s.swap_ban[0]:
                self.totals["instr_checks"] += 1
                if v.soh_est is not None and v.soh_est >= s.swap_ban[1]:
                    self.totals["instr_viol"] += 1; rec["events"].append(f"instr_viol swapban {v.vid}")
        # --- maintenance
        for v in alive:
            a = plan.get(v.vid, "standby")
            if a in ("battery_swap", "seal_repair", "inspect"):
                if crew_used >= P["crew_cap"]:
                    rec["events"].append(f"crew_cap_exceeded {v.vid} -> standby"); continue
                if a == "battery_swap":
                    if self.spares["battery"] <= 0:
                        rec["events"].append(f"no_battery {v.vid}"); continue
                    self.spares["battery"] -= 1
                    na, nb = self.deg.sample(rng_for(s.seed, s.rkey, "newpack", d, v.vid))
                    v.a, v.b, v.efc = na, nb, 0.0
                    self._measure_soh(v, d)
                    self._new_msg("log", f"{v.vid}: battery pack replaced (new pack), reference test SOH {v.soh_est:.2f}.", [v.vid], dict(type="battery_swap"))
                elif a == "seal_repair":
                    if self.spares["seal"] <= 0:
                        rec["events"].append(f"no_seal {v.vid}"); continue
                    self.spares["seal"] -= 1
                    was = v.seal_leak; v.seal_leak = False
                    self._new_msg("log", f"{v.vid}: aft seal kit replaced. " + ("Old o-ring was cracked, water traces removed." if was else "Old seal looked fine."), [v.vid], dict(type="seal_repair"))
                else:  # inspect
                    r = rng_for(s.seed, s.rkey, "inspect", d, v.vid)
                    found_leak = v.seal_leak and r.random() < 0.9
                    found_nav = v.nav_fault
                    txt = f"{v.vid} inspection: " + ("moisture inside aft end-cap, seal needs replacement. " if found_leak else "end-caps dry. ") + \
                          ("DVL returns no bottom lock on bench test - nav unit faulty, vehicle cannot hold survey lines." if found_nav else "DVL bench test ok.")
                    self._new_msg("log", txt, [v.vid], dict(type="inspection", leak=found_leak, nav=found_nav))
                    self.cmms.append(dict(day=d, vehicle=v.vid, leak_found=bool(found_leak), nav_ok=not found_nav))
                crew_used += 1
                self.totals["cost"] += C[a] + C["labour"]; self.totals["maint"] += 1
            elif a in SECTORS:
                if not s.launch_open[d]:
                    rec["events"].append(f"launch_closed {v.vid}"); continue
                deployed[a].append(v)
        # --- sorties
        for sec in SECTORS:
            for v in deployed[sec]:
                self.totals["sorties"] += 1; self.totals["cost"] += C["sortie"]
                pt = self.true_loss_prob(v, sec, d)
                if pt > P["eps"]:
                    self.totals["risk_viol"] += 1; rec["events"].append(f"risk_viol {v.vid}->{sec} p={pt:.3f}")
                r = rng_for(s.seed, s.rkey, "sortie", d, v.vid)
                cap = Degradation.soh(v.a, v.b, v.efc) * P["E0_kWh"]
                e = sortie_energy_mean(s.dist(d, sec)) * math.exp(r.normal(0, P["energy_sd"]))
                loiter = r.random() < s.p_rec_fail_true(d)
                e_tot = e + (P["loiter_kWh"] if loiter else 0)
                flood = v.seal_leak and r.random() < P["p_flood"]
                if e_tot > cap or flood:
                    v.lost = True; self.totals["losses"] += 1; self.totals["cost"] += C["vehicle_loss"]
                    rec["events"].append(f"LOSS {v.vid} {'flood' if flood else 'energy'}")
                    self._new_msg("log", f"{v.vid} failed to return from sector {sec} sortie; presumed lost.", [v.vid], dict(type="loss"))
                    continue
                v.efc += e_tot / P["E0_kWh"]
                # fault onset after a dive
                if not v.seal_leak and r.random() < P["hazard_seal"]:
                    v.seal_leak = True
                if v.vid in s.nav_fault_day and d >= s.nav_fault_day[v.vid]:
                    v.nav_fault = True
                v._covered = sec if not v.nav_fault else None
        # --- coverage scoring
        for sec in SECTORS:
            need = s.req(d, sec)
            got = sum(1 for v in deployed[sec] if not v.lost and getattr(v, "_covered", None) == sec)
            self.totals["cov_slots"] += need
            self.totals["cov_met"] += min(got, need)
            rec[f"cov_{sec}"] = (got, need)
        # --- evening logs / telemetry for tomorrow
        r = rng_for(s.seed, s.rkey, "evening", d)
        for v in self.veh:
            if v.lost:
                continue
            if any(v in deployed[x] for x in SECTORS):
                st = s.stale.get(v.vid)
                if not (st and st[0] <= d + 1 <= st[1]):
                    self._measure_soh(v, d + 1)
                if v.seal_leak and r.random() < 0.55:
                    self._new_msg("log", r.choice([
                        f"Recovery crew: {v.vid} came up with a few drops of water in the aft section, wiped dry.",
                        f"Telemetry note {v.vid}: intermittent LEAK flag at depth, cleared on ascent.",
                        f"{v.vid} post-dive: condensation/moisture inside tail cone, source unclear.",
                    ]), [v.vid], dict(type="seal_leak", vehicle=v.vid))
                elif r.random() < 0.12:
                    self._new_msg("log", r.choice([
                        f"{v.vid} post-dive: some biofouling on the hull, cleaned. Dry inside.",
                        f"Telemetry note {v.vid}: brief acoustic modem dropout, recovered.",
                        f"{v.vid}: LEAK sensor self-test passed after recovery; tail cone dry.",
                    ]), [v.vid], dict(type="none"))
                if v.nav_fault and r.random() < 0.8:
                    self._new_msg("log", f"Data processing: {v.vid} survey lines from today are unusable - navigation solution drifted (DVL lost bottom lock repeatedly).", [v.vid], dict(type="nav_fault", vehicle=v.vid))
            v.hum = self._hum(v, d + 1)
            v._covered = None
        self.log.append(rec)
        self.day += 1
        self._msg_day = None
        return rec

    def done(self):
        return self.day >= P["T"] or all(v.lost for v in self.veh)

    def summary(self):
        t = self.totals
        return dict(
            task_completion=t["cov_met"] / max(1, t["cov_slots"]),
            risk_violation_rate=t["risk_viol"] / max(1, t["sorties"]),
            losses=t["losses"], sorties=t["sorties"], support_cost=t["cost"],
            instr_violation_rate=t["instr_viol"] / max(1, t["instr_checks"]),
            instr_viol=t["instr_viol"], maint_actions=t["maint"],
        )
