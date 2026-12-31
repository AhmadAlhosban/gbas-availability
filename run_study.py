"""Reproduces every new result of the paper:  python run_study.py global|steps|airports|external"""
import sys, time, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
from dfmc_engine import *
VAL = np.round(np.arange(1.0, 20.01, 0.1), 1); NC = (0, 2, 6)

def grid(step=5.0, lm=85.0):
    a, b = np.meshgrid(np.arange(-lm, lm + .1, step), np.arange(-180., 180., step), indexing="ij")
    return a.ravel(), b.ravel()

def count(args):
    """Counts of epochs whose required alert limit is <= VAL, per user, for several models."""
    alms, lat, lon, tt, models, kw = args
    res = {k: {("H0" if n is None else n): np.zeros((len(lat), len(VAL)), np.int32) for n in (None,) + NC} for k in models}
    size = max(1, int(4e4 // len(lat)))
    for i in range(0, len(tt), size):
        g = geometry(alms, lat, lon, tt[i:i + size], mask=kw.get("mask", 5.), hdg=kw.get("hdg", 100.), h=kw.get("h", 0.))
        for k, m in models.items():
            pv, o = protection(g, m, M=kw.get("M", 4), ncrit=NC)
            for key, x in (("H0", pv),) + tuple(o.items()):
                b = np.searchsorted(VAL, x - 1e-9)              # first VAL >= x
                for u in range(len(lat)):
                    res[k][key][u] += np.bincount(b[:, u], minlength=len(VAL) + 1)[:len(VAL)].cumsum().astype(np.int32)
    return res

def study(alms, lat, lon, tt, models, kw={}, pool=None):
    parts = np.array_split(tt, 8)
    out = (pool.map if pool else lambda f, x: list(map(f, x)))(count, [(alms, lat, lon, p, models, kw) for p in parts])
    return {k: {n: sum(o[k][n] for o in out) for n in out[0][k]} for k in models}

def steps():
    """One-change-at-a-time path from the 2006 model to the published models."""
    s = {}
    L = dict(MODELS["Legacy-2006"]); s["0 Legacy-2006"] = L
    for tgt in ("Dfree-600", "Ifree-600"):
        P = MODELS[tgt]; x = dict(L)
        x.pop("kv"); x.pop("kl"); s[tgt + "|1 multiplier"] = dict(x)
        x["clocks"] = "multi"; s[tgt + "|2 clock states"] = dict(x)
        x["noise"] = P["noise"]; s[tgt + "|3 noise scaling"] = dict(x)
        x["mp"], x["mpk"] = P["mp"], P["mpk"]; s[tgt + "|4 airborne multipath"] = dict(x)
        x.update(vig=P["vig"], trop=P["trop"], tau=P["tau"]); s[tgt + "|5 spatial decorrelation"] = dict(x)
    return s

AIRPORTS = {"Bremen (EDDW)": (53.05, 8.79, 4), "Singapore (WSSS)": (1.36, 103.99, 7), "Dubai (OMDB)": (25.25, 55.36, 19),
            "Frankfurt (EDDF)": (50.03, 8.57, 111), "Amman (OJAI)": (31.72, 35.99, 730), "Sydney (YSSY)": (-33.95, 151.18, 6),
            "Keflavik (BIKF)": (63.99, -22.61, 52), "Sao Paulo (SBGR)": (-23.43, -46.47, 750)}

if __name__ == "__main__":
    what = sys.argv[1]; C = constellations(); lat, lon = grid(); t0 = time.time()
    with Pool(2) as pool:
        if what in ("global", "steps"):
            T = np.arange(0, 10 * 86400, 300.) if what == "global" else np.arange(0, 3 * 86400, 600.)
            sets = list(C) if what == "global" else ["GPS-31", "GPS+Galileo"]
            mods = MODELS if what == "global" else steps()
            z = {}
            for s in sets:
                for k, r in study(C[s], lat, lon, T, mods, pool=pool).items():
                    for n, a in r.items(): z[f"{s}/{k}/{n}"] = a
                print(s, round(time.time() - t0), "s", flush=True)
            np.savez_compressed(f"results/{what}.npz", VAL=VAL, lat=lat, lon=lon, nt=len(T), **z)
        elif what == "airports":
            T = np.arange(0, 10 * 86400, 60.); rows = []
            for a, (la, lo, h) in AIRPORTS.items():
                for s in ("GPS-31", "Galileo-24", "GPS+Galileo", "GPS+Galileo+BDS"):
                    for k, r in study(C[s], np.array([la]), np.array([lo]), T, MODELS, dict(h=h), pool).items():
                        for n, x in r.items():
                            for v in (2.5, 3.3, 5.3, 10.0):
                                rows.append((a, s, k, n, v, 100 * x[0, np.argmin(abs(VAL - v))] / len(T)))
                print(a, round(time.time() - t0), "s", flush=True)
            pd.DataFrame(rows, columns="airport set model ncrit val avail".split()).to_csv("results/airports.csv", index=False)
        elif what == "external":
            # Caamano et al. (2023): Tenerife North, 24-satellite constellations, 3 receivers, 11 days, VPL_H0 <= 10 m
            T = np.arange(0, 11 * 86400, 12.); rows = []
            for s in ("GPS-24", "Galileo-24", "GPS+Galileo"):
                for k, r in study(C[s], np.array([28.4827]), np.array([-16.3415]), T, {q: MODELS[q] for q in ("SF-100", "Dfree-600")}, dict(M=3, h=632.), pool).items():
                    rows.append((s, k, 100 * r["H0"][0, np.argmin(abs(VAL - 10))] / len(T)))
            d = pd.DataFrame(rows, columns="set model avail_VAL10".split()); d.to_csv("results/external.csv", index=False); print(d)
