"""Fit a fleet capacity-fade model to the NASA Randomized Battery Usage data set.

Source: NASA Prognostics Center of Excellence, "Randomized Battery Usage Data Set"
(Bole, Kulkarni, Daigle, 2014). Only room-temperature cells are used (RW3-RW6,
RW13-RW20). For each cell we compute the capacity (Ah) of every
'reference discharge' step by coulomb counting, convert the cumulative
random-walk discharge throughput into equivalent full cycles (EFC), and fit

    C(n) / C0 = 1 - a * n**b                                  (power-law fade)

per cell by nonlinear least squares. The across-cell distribution of (a, b)
and the residual std are the stochastic degradation parameters used by the
UUV simulator and by the verifier's Monte Carlo.
"""
import glob, json, os, sys
import numpy as np
import scipy.io as sio
from scipy.optimize import curve_fit

ROOT = sys.argv[1]
OUT = sys.argv[2]


def steps_of(path):
    m = sio.loadmat(path, simplify_cells=True)
    return m["data"]["step"]


def cell_curve(path):
    st = steps_of(path)
    caps, efc = [], []
    thr_ah = 0.0
    for s in st:
        t = np.atleast_1d(np.asarray(s["relativeTime"], float))
        i = np.atleast_1d(np.asarray(s["current"], float))
        if t.size < 2:
            continue
        q = np.trapezoid(np.clip(i, 0, None), t) / 3600.0  # discharge Ah (positive current = discharge)
        com = str(s["comment"]).lower()
        if com.startswith("reference discharge"):
            if t[-1] - t[0] < 600 or q < 0.3:  # aborted reference test (logged, excluded)
                continue
            caps.append(q)
            efc.append(thr_ah)
        else:
            thr_ah += q
    caps, efc = np.array(caps), np.array(efc)
    if caps.size < 4:
        return None
    c0 = caps[0]
    n = efc / c0  # equivalent full cycles relative to initial capacity
    return n, caps / c0, c0


def fade(n, a, b):
    return 1.0 - a * np.power(np.maximum(n, 1e-9), b)


rows = {}
for p in sorted(glob.glob(os.path.join(ROOT, "**", "RW*.mat"), recursive=True)):
    name = os.path.basename(p)[:-4]
    r = cell_curve(p)
    if r is None:
        continue
    n, y, c0 = r
    try:
        (a, b), _ = curve_fit(fade, n, y, p0=[1e-3, 1.0], bounds=([0, 0.2], [1, 2.5]), maxfev=20000)
    except Exception as e:  # pragma: no cover
        print("fit failed", name, e)
        continue
    res = y - fade(n, a, b)
    rows[name] = dict(c0_Ah=float(c0), a=float(a), b=float(b), resid_std=float(res.std()),
                      n_ref=int(n.size), efc_max=float(n.max()), soh_end=float(y[-1]),
                      n=n.tolist(), soh=y.tolist())
    print(f"{name}: C0={c0:.3f}Ah a={a:.3e} b={b:.3f} sd={res.std():.4f} refs={n.size} EFCmax={n.max():.0f} SOHend={y[-1]:.3f}")

A = np.array([[v["a"], v["b"]] for v in rows.values()])
la = np.log(A[:, 0])
summary = dict(
    cells=list(rows),
    loga_mean=float(la.mean()), loga_std=float(la.std(ddof=1)),
    b_mean=float(A[:, 1].mean()), b_std=float(A[:, 1].std(ddof=1)),
    corr_loga_b=float(np.corrcoef(la, A[:, 1])[0, 1]),
    resid_std=float(np.mean([v["resid_std"] for v in rows.values()])),
)
print(json.dumps(summary, indent=1))
json.dump(dict(summary=summary, cells=rows), open(OUT, "w"))
