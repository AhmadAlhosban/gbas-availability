"""DFMC GBAS predicted protection-level engine (version 2).

Differences from version 1 (gbas_engine.py):
  * published dual-frequency error models (Dfree / Ifree) next to the 2006 legacy model;
  * fault-free multiplier K_ffmd = 5.847 (M = 4) for all published models;
  * one receiver-clock state per constellation;
  * every epoch is reduced to the smallest alert limit it supports, so availability can be
    read at any VAL from one run.
Author: A. Alhosban, Amman Arab University.
"""
import numpy as np
from gbas_engine import (AAD, GAD, H_IONO, R_E_IONO, almanac_path, enu_basis, llh2ecef,
                         read_yuma, sat_ecef)

KFFMD = {2: 5.762, 3: 5.810, 4: 5.847}
KMD = {2: 2.935, 3: 2.898, 4: 2.878}
S2 = np.sqrt(0.5)       # 100 s -> 600 s Dfree smoothing, treated as 200 s
IF = 2.58               # L1/L5 ionosphere-free noise factor

# noise: scale on GAD and AAD;  mp: airborne multipath model;  vig/trop: mm/km;  tau: smoothing memory (s)
MODELS = {
    "Legacy-2006": dict(kv=6.9, kl=7.0, clocks="single", noise=0.5, mp="AMD-A/2", vig=4., trop=0., tau=100.),
    "SF-100":      dict(clocks="multi", noise=1.0,     mp="L1",      mpk=1.0, vig=4., trop=5., tau=100.),
    "Dfree-600":   dict(clocks="multi", noise=S2,      mp="L1",      mpk=S2,  vig=4., trop=5., tau=0.),
    "Ifree-600":   dict(clocks="multi", noise=IF * S2, mp="Ifree",   mpk=S2,  vig=0., trop=5., tau=0.),
    "Ifree-100":   dict(clocks="multi", noise=IF,      mp="Ifree",   mpk=1.0, vig=0., trop=5., tau=100.),
}


def components(el, m, M=4, x_air=5400.0, v_air=72.0):
    """Ground, receiver-noise, multipath(+antenna) and spatial-decorrelation sigmas (m)."""
    e = lambda c: np.exp(-el / c)
    a0, a1, t0, a2 = GAD["C"]
    core = np.where(el > 35, a0 + a1 * e(t0), 0.24)
    ng, nr = m.get("noise_g", m["noise"]), m.get("noise_r", m["noise"])
    gnd = ng * np.sqrt(core ** 2 / M + a2 ** 2)
    b0, b1, bt = AAD["B"]
    rx = nr * (b0 + b1 * e(bt))
    k = m.get("mpk", 1.0)
    if m["mp"].startswith("AMD"):
        air = (0.13 + 0.53 * e(10.0)) / {"AMD-A": 1, "AMD-A/2": 2}[m["mp"]]
    elif m["mp"] == "L1":
        air = np.hypot(k * (0.11 + 0.03 * e(80.)), 0.065 + 0.20 * e(14.))
    else:
        air = np.hypot(k * (0.26 + 0.08 * e(80.)), 0.17 + 0.50 * e(15.))
    fpp = 1 / np.sqrt(1 - (R_E_IONO * np.cos(np.radians(el)) / (R_E_IONO + H_IONO)) ** 2)
    dec = fpp * np.hypot(m["vig"], m["trop"]) * 1e-6 * (x_air + 2 * m["tau"] * v_air)
    return gnd, rx, air, dec


def sigma2(el, m, M=4):
    return sum(c ** 2 for c in components(el, m, M))


def geometry(alms, lat, lon, tt, mask=5.0, hdg=100.0, h=0.0):
    """Visible-first compacted geometry: el, vis, G[:, :, :, 0:3], constellation index."""
    S = np.concatenate([sat_ecef(a, tt + a[0, 2]) for a in alms], 1)
    cid = np.concatenate([np.full(len(a), i) for i, a in enumerate(alms)])
    U = llh2ecef(lat, lon, h)
    eb, nb, ub = enu_basis(lat, lon)
    d = S[:, None] - U[None, :, None]
    d /= np.linalg.norm(d, axis=-1)[..., None]
    le, ln, lu = (np.einsum("tpnk,pk->tpn", d, b) for b in (eb, nb, ub))
    el = np.degrees(np.arcsin(np.clip(lu, -1, 1)))
    vis = el >= mask
    nmax = vis.sum(-1).max()
    o = np.argsort(~vis, axis=-1, kind="stable")[..., :nmax]
    tk = lambda x: np.take_along_axis(x, o, -1)
    s, c = np.sin(np.radians(hdg)), np.cos(np.radians(hdg))
    le, ln, lu = tk(le), tk(ln), tk(lu)
    return tk(el), tk(vis), np.stack([-(ln * c + le * s), -(-ln * s + le * c), -lu], -1), cid[o]


def protection(geom, m, M=4, gpa=3.0, lal=17.0, ncrit=(2,), full=False):
    """Per epoch/user: PVPL and, for each n in ncrit, the smallest VAL at which the epoch is available.
    A removal that breaks LAL or observability gets PVPL = inf, i.e. the satellite is critical at any VAL."""
    el, vis, L, cid = geom
    ncon = cid.max() + 1
    kv, kl = m.get("kv", KFFMD[M]), m.get("kl", KFFMD[M])
    nclk = 1 if m["clocks"] == "single" else ncon
    clk = np.ones(vis.shape + (1,)) if nclk == 1 else (cid[..., None] == np.arange(ncon)).astype(float)
    use = vis.copy()
    ghost = np.zeros(vis.shape[:2] + (nclk,), bool)
    if nclk > 1:                                  # a constellation with < 2 satellites adds nothing
        cnt = (clk * vis[..., None]).sum(2)
        ghost = cnt < 2
        use &= ~np.any(ghost[:, :, None, :] & (clk > 0), -1)
    G = np.concatenate([L, clk], -1)
    w = np.where(use, 1 / sigma2(np.where(vis, el, 45.), m, M), 0.)
    A = np.einsum("tpni,tpn,tpnj->tpij", G, w, G, optimize=True)
    idx = np.arange(nclk)
    A[..., 3 + idx, 3 + idx] += ghost
    need = 3 + nclk - ghost.sum(-1)
    good = use.sum(-1) >= need
    A[~good] = np.eye(3 + nclk)
    P = np.linalg.inv(A)
    c = np.zeros(3 + nclk); c[0], c[2] = np.tan(np.radians(gpa)), 1.
    Pg = np.einsum("tpij,tpnj->tpni", P, G)
    den = 1 - w * np.einsum("tpni,tpni->tpn", G, Pg)
    vv = np.einsum("i,tpij,j->tp", c, P, c); ll = P[..., 1, 1]
    bad = use & ((den < 1e-9) | (use.sum(-1) <= need)[..., None])
    dn = np.where(bad | ~use, 1., den)
    vk = kv * np.sqrt(vv[..., None] + w * (Pg @ c) ** 2 / dn)
    lk = kl * np.sqrt(ll[..., None] + w * Pg[..., 1] ** 2 / dn)
    vk = np.where(bad | (lk > lal), np.inf, vk)
    vk = np.where(use, vk, -np.inf)
    pv = np.where(good & (kl * np.sqrt(ll) <= lal), kv * np.sqrt(vv), np.inf)
    srt = -np.sort(-vk, -1)
    out = {n: np.maximum(pv, srt[..., n]) for n in ncrit}
    if full:
        s = np.einsum("tpni,i->tpn", Pg, c) * w
        return pv, out, vk, s, use
    return pv, out


def constellations():
    a = lambda f: read_yuma(almanac_path(f))
    g, e, b, g31 = a("alm_gps_ed259.txt"), a("alm_gal_ed259.txt"), a("almbeidou24.txt"), a("alm01jan2020.txt")
    return {"GPS-24": [g], "GPS-31": [g31], "Galileo-24": [e], "BDS-24": [b],
            "GPS+Galileo": [g, e], "GPS+Galileo+BDS": [g, e, b]}
