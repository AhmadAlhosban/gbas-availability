# =============================================================================
#  GBAS availability engine - self-contained version for Google Colab / Jupyter
#  Author: Dr Ahmad Alhosban, Amman Arab University
#  Paste this whole file into ONE Colab cell and run it, or upload it and use
#  %run gbas_colab.py . No GitHub, no extra files, no command-line arguments.
#  Almanacs: Stanford MAAST (c) 2020 Leland Stanford Junior University,
#  distributed freely with this notice. Benchmark: 2006 AVIGA runs (thesis).
# =============================================================================
"""
GBAS availability engine (DO-245A / ICAO Annex 10 style).

Author: A. Alhosban.
Independent implementation from the published standards; no AVIGA code is used.

Pipeline
  1. Satellite ECEF positions from almanac (ICD-GPS-200 Kepler model) or a Walker constellation.
  2. For each user point and epoch: elevation/azimuth in a runway-aligned frame.
  3. Per-satellite sigma^2 = sigma_gnd^2 + sigma_air^2 (+ iono + tropo)  [DO-245A eq. 2-x]
  4. Predicted protection levels  PVPL = K_ffd * sqrt(c' P c),  PLPL = K_ffd * sqrt(P_yy)
       with P = (G' W G)^-1  (exact identity: sum_i S_ji^2 sigma_i^2 = P_jj)
  5. Critical satellites: a satellite is critical if removing it drives PVPL>VAL or PLPL>LAL.
     The epoch is available if PVPL<=VAL, PLPL<=LAL and #critical <= N_crit_max.
     Removal is computed with a rank-1 (Sherman-Morrison) downdate, fully vectorised.
  6. Availability per user point = fraction of available epochs; area/grid statistics.
"""
import numpy as np

MU = 3.986005e14          # WGS-84 GM (ICD-GPS-200)
OMEGA_E = 7.2921151467e-5  # Earth rotation rate
A_WGS = 6378137.0
F_WGS = 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)
R_E_IONO = 6378.1363e3
H_IONO = 350e3

# ----------------------------------------------------------------------------------------
# Constellations
# ----------------------------------------------------------------------------------------
def read_yuma(text):
    """Read a YUMA almanac file -> array rows:
    [prn, ecc, toa, incl, rora, sqrtA, raan0, argp, M0, af0, af1, week]"""
    keys = {"ID": 0, "Eccentricity": 1, "Time of Applicability": 2, "Orbital Inclination": 3,
            "Rate of Right Ascen": 4, "SQRT(A)": 5, "Right Ascen at": 6,
            "Argument of Perigee": 7, "Mean Anom": 8, "Af0": 9, "Af1": 10, "week": 11}
    rows, cur = [], None
    for line in text.splitlines():
        if line.startswith("****"):
            if cur is not None:
                rows.append(cur)
            cur = [np.nan] * 12
            continue
        if ":" not in line or cur is None:
            continue
        k, v = line.split(":", 1)
        for name, idx in keys.items():
            if k.strip().startswith(name):
                try:
                    cur[idx] = float(v.split()[0])
                except ValueError:
                    pass
                break
        if k.strip().startswith("Health"):
            cur.append(float(v.split()[0]))
    if cur is not None:
        rows.append(cur)
    arr = np.array([r[:12] for r in rows if (len(r) < 13 or r[12] == 0)], float)
    return arr


def walker(total, planes, phasing, sma, incl_deg, raan0_deg=0.0, toa=0.0):
    """Walker i:T/P/F constellation as almanac rows (circular orbits)."""
    per = total // planes
    rows = []
    for p in range(planes):
        raan = np.deg2rad(raan0_deg + 360.0 * p / planes)
        for s in range(per):
            M = np.deg2rad(360.0 * s / per + 360.0 * phasing * p / total)
            rows.append([p * per + s + 1, 0.0, toa, np.deg2rad(incl_deg), 0.0,
                         np.sqrt(sma), raan, 0.0, M, 0.0, 0.0, 0])
    return np.array(rows, float)


def sat_ecef(alm, t):
    """ECEF positions (n_t, n_sat, 3) at times t (s, same time base as toa)."""
    t = np.atleast_1d(t)[:, None]
    e, toa, i, rora, sqa, raan0, w, M0 = (alm[:, k][None, :] for k in (1, 2, 3, 4, 5, 6, 7, 8))
    a = sqa ** 2
    n = np.sqrt(MU / a ** 3)
    tk = t - toa
    M = M0 + n * tk
    E = M.copy()
    for _ in range(30):
        E = M + e * np.sin(E)
    nu = np.arctan2(np.sqrt(1 - e ** 2) * np.sin(E), np.cos(E) - e)
    u = nu + w
    r = a * (1 - e * np.cos(E))
    xo, yo = r * np.cos(u), r * np.sin(u)
    Om = raan0 + (rora - OMEGA_E) * tk - OMEGA_E * toa
    x = xo * np.cos(Om) - yo * np.cos(i) * np.sin(Om)
    y = xo * np.sin(Om) + yo * np.cos(i) * np.cos(Om)
    z = yo * np.sin(i)
    return np.stack([x, y, z], -1)


def positions(alm, tt):
    """Satellite positions for one almanac array, or a list of almanacs (multi-constellation).
    For a list, each constellation is propagated from its own time of applicability + tt,
    i.e. tt is 'elapsed time' and the relative phasing between constellations is nominal."""
    if isinstance(alm, (list, tuple)):
        return np.concatenate([sat_ecef(a, tt + a[0, 2]) for a in alm], axis=1)
    return sat_ecef(alm, tt)


def llh2ecef(lat, lon, h=0.0):
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    N = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.stack([(N + h) * np.cos(lat) * np.cos(lon),
                     (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - E2) + h) * np.sin(lat)], -1)


# ----------------------------------------------------------------------------------------
# Error model (DO-245A / thesis Ch.4)
# ----------------------------------------------------------------------------------------
GAD = {  # a0, a1, theta0, a2   (single-frequency / standard)
    "A": (0.5, 1.65, 14.3, 0.08),
    "B": (0.16, 1.07, 15.5, 0.08),
    "C": (0.15, 0.84, 15.5, 0.04),
}
AAD = {"A": (0.15, 0.43, 6.9), "B": (0.11, 0.13, 4.0)}
AMD = (0.13, 0.53, 10.0)

# K_ffd (predicted PL multiplier) for M=4 reference receivers, and default max critical SVs
# K-factors: calibration against the 2006 AVIGA runs shows the fault-free missed-detection
# multipliers (K_ffmd, M=4) reproduce the reference results; K_ffd (5.158) is kept as an option.
K_FFD = {"C": (5.847, 5.847), "D": (6.9, 7.0), "E": (6.9, 7.0), "F": (6.9, 7.0)}
K_FFD_PRED = {"C": (5.158, 5.158), "D": (5.158, 5.158), "E": (5.5, 5.5), "F": (5.7, 6.0)}
LAL_DEFAULT = {"C": 40.0, "D": 17.0, "E": 17.0, "F": 17.0}


def sigma2(el_deg, cfg):
    """Per-satellite total error variance (m^2)."""
    th = el_deg
    df = cfg.get("df", False)
    g_scale = 0.5 if df else 1.0
    a_scale = cfg.get("aad_scale", 0.5 if df else 1.0)
    M = cfg.get("M", 4)
    gad = cfg["gad"]
    a0, a1, t0, a2 = GAD[gad]
    if gad == "C":
        hi = th > 35
        rms_core = np.where(hi, a0 + a1 * np.exp(-th / t0), 0.24)
        a2v = 0.04
    else:
        rms_core = a0 + a1 * np.exp(-th / t0)
        a2v = a2
    s_gnd2 = (g_scale * rms_core) ** 2 / M + (g_scale * a2v) ** 2
    b0, b1, bt = AAD[cfg["aad"]]
    s_rx = a_scale * (b0 + b1 * np.exp(-th / bt))
    k = cfg.get("mp_div", 1.0)
    s_mp = (AMD[0] + AMD[1] * np.exp(-th / AMD[2])) / k
    s_air2 = s_rx ** 2 + s_mp ** 2
    # residual ionosphere
    fpp = 1.0 / np.sqrt(1 - (R_E_IONO * np.cos(np.deg2rad(th)) / (R_E_IONO + H_IONO)) ** 2)
    s_vig = cfg.get("sigma_vig", 4e-6)
    s_iono = fpp * s_vig * (cfg.get("x_air", 5400.0) + 2 * cfg.get("tau", 100.0) * cfg.get("v_air", 72.0))
    # residual troposphere (sigma_N = 0 in the thesis baseline)
    sN, h0, dh = cfg.get("sigma_N", 0.0), cfg.get("h0", 15000.0), cfg.get("dh", 200.0)
    s_tropo = sN * h0 * 1e-6 / np.sqrt(0.002 + np.sin(np.deg2rad(th)) ** 2) * (1 - np.exp(-dh / h0))
    return s_gnd2 + s_air2 + s_iono ** 2 + s_tropo ** 2


# ----------------------------------------------------------------------------------------
# Availability core
# ----------------------------------------------------------------------------------------
def enu_basis(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    e = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
    n = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
    u = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    return e, n, u


def availability(alm, lat, lon, times, cfg, return_epochs=False):
    """
    alm   : almanac rows (one or several constellations concatenated)
    lat/lon: user points (1-D arrays, degrees); times: epochs (s)
    cfg   : dict(gsl, val, lal, ncrit, mask, gad, aad, df, mp_div, rwy_hdg, gpa, ...)
    returns availability fraction per user point (and optionally the epoch flags)
    """
    lat = np.atleast_1d(lat).astype(float)
    lon = np.atleast_1d(lon).astype(float)
    U = llh2ecef(lat, lon, cfg.get("h", 0.0))
    eb, nb, ub = enu_basis(lat, lon)
    hdg = np.deg2rad(cfg.get("rwy_hdg", 100.0))
    gpa = np.deg2rad(cfg.get("gpa", 2.7))
    kv, kl = K_FFD[cfg.get("gsl", "D")]
    kv, kl = cfg.get("k_v", kv), cfg.get("k_l", kl)
    VAL = cfg["val"]
    LAL = cfg.get("lal", LAL_DEFAULT[cfg.get("gsl", "D")])
    ncrit = cfg.get("ncrit", 10)
    mask = cfg.get("mask", 5.0)
    cvec = np.array([np.tan(gpa), 0.0, 1.0, 0.0])        # vertical along glide path
    lvec = np.array([0.0, 1.0, 0.0, 0.0])                 # cross-track
    ok_all = np.zeros((len(times), len(lat)), bool)
    chunk = 64
    for t0 in range(0, len(times), chunk):
        tt = times[t0:t0 + chunk]
        S = positions(alm, tt)                             # (T, N, 3)
        d = S[:, None, :, :] - U[None, :, None, :]         # (T, P, N, 3)
        rng = np.linalg.norm(d, axis=-1)
        los = d / rng[..., None]
        le = np.einsum("tpnk,pk->tpn", los, eb)
        ln = np.einsum("tpnk,pk->tpn", los, nb)
        lu = np.einsum("tpnk,pk->tpn", los, ub)
        el = np.degrees(np.arcsin(np.clip(lu, -1, 1)))
        # runway frame: x along track (heading), y cross-track (left), z up
        along = ln * np.cos(hdg) + le * np.sin(hdg)
        cross = -ln * np.sin(hdg) + le * np.cos(hdg)
        vis = el >= mask
        w = np.where(vis, 1.0 / sigma2(np.where(vis, el, 45.0), cfg), 0.0)
        G = np.stack([-along, -cross, -lu, np.ones_like(lu)], -1)  # (T,P,N,4)
        A = np.einsum("tpni,tpn,tpnj->tpij", G, w, G)
        nvis = vis.sum(-1)
        good = nvis >= 4
        A = A + (~good)[..., None, None] * np.eye(4)
        P = np.linalg.inv(A)
        vv = np.einsum("i,tpij,j->tp", cvec, P, cvec)
        ll = P[..., 1, 1]
        pvpl = kv * np.sqrt(np.maximum(vv, 0))
        plpl = kl * np.sqrt(np.maximum(ll, 0))
        base_ok = good & (pvpl <= VAL) & (plpl <= LAL)
        # critical satellites via rank-1 downdate:  P' = P + w P g g' P / (1 - w g'Pg)
        Pg = np.einsum("tpij,tpnj->tpni", P, G)             # (T,P,N,4)
        gPg = np.einsum("tpni,tpni->tpn", G, Pg)
        den = 1.0 - w * gPg
        cPg = np.einsum("i,tpni->tpn", cvec, Pg)
        lPg = Pg[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            vv_k = vv[..., None] + w * cPg ** 2 / den
            ll_k = ll[..., None] + w * lPg ** 2 / den
        singular = vis & ((den <= 1e-9) | (nvis[..., None] <= 4))
        crit = vis & (singular | (kv * np.sqrt(np.abs(vv_k)) > VAL) | (kl * np.sqrt(np.abs(ll_k)) > LAL))
        ncr = crit.sum(-1)
        ok_all[t0:t0 + chunk] = base_ok & (ncr <= ncrit)
    avail = ok_all.mean(0)
    return (avail, ok_all) if return_epochs else avail


def global_grid(step=5.0, lat_max=90.0):
    la = np.arange(-lat_max, lat_max + 1e-9, step)
    lo = np.arange(-180.0, 180.0, step)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    return LA.ravel(), LO.ravel()


def summarize(avail, lat, weight="grid"):
    if weight == "area":
        w = np.cos(np.deg2rad(lat))
        mean = np.sum(w * avail) / np.sum(w)
    else:
        mean = avail.mean()
    return dict(max=100 * avail.max(), min=100 * avail.min(), mean=100 * mean)


# ----------------------------------------------------------------------------
# Embedded data (gzip + base64) - almanacs and the 2006 benchmark table
# ----------------------------------------------------------------------------
import base64 as _b64, gzip as _gz, io as _io, time as _time
import pandas as pd

_ALM = {
 "almmops.txt": "H4sIAHNkJWsC/+2az2/TMBSA7/krfOyK6N4P+9nmVolJ7AAbZRLnrGRbRJtOaRDiv8fpCqtgkyzNh1l1en21E/vT83tfMp0+XOpr03xXSllgVa/WdVcv1c2mV5eLT28B1T5qWp2/f6eeuwCrD029Gu6eDgGA6my5bLqhb5ft8OvfKJhBddWuG7W5UfP7+1W7rK/bVQicbE/GWNYahGcwjnPRX7dDvVLn3XLVdvXQbrpJX3/bxcHMG+8ZwTmpFvWwG3DR3t4Nar4N00/60+0+EKovnxdXk/mJUpO1wlM6Obwpg4ZnQgDOVgf/V/Wgri7mf+cL42gbwqwzoM/eQFiGeX/7Yx0edJz5sunb26Y5uD2oPjZ1p+bdZv04yMEyaLFeHBqE/Wg3sF+CJxZ1tx4P1xgNIRon29On4/+P/hm2/dkdDTBU1TSGEIokhAohKQghRyzesdPZEMKRhHAhJAkhwNZp0Wz+7PmrJ0RHEqILISkIseTFEGuL2RBiIgkxx0qIceDJChiTghDUSF47q302p4xEEiKFkBSEMJAhxx4pG0JsJCG2EJKCEKMRws9BPoS4SEJcISRJDjEStkFjRjnERxLij5YQy+Qceb+rVF9ahnhDAtqYbJpdhDhAEAogCQAhMM56YCe5dDIYaVQRCyAJADE+CDMPYGw2GSRSqCIVQBIAogmN1zb0MtkAEulT8Wh9KoYo7Ywzo996sU5lAWTnOZ8aJFKnoi6AJABEC4cTRuShBskCkEibiqYAkgAQQR6rVIMumyI1UqaiFEBSHDGewCMTcTYZJNKl4tG6VBKx4ljv7OeLRZkOoh1Q23yK1EiViq4AkgCQ0L7g+FIX8skgkSYVfQEkBSDhsyGPniWbDEKRJpWgAJIAEAzTgniibNpcijSpdLQmlS1qF97YGU7R5qIEB2KJszGpFGlSiQogKdrc8EUIM7BkU4NQpEklLoCkOGIcC4Y+xucDSKRJJV0ASaPagwPhoFNfAyC/ATkK4aMgMwAA",
 "alm_gps_ed259.txt": "H4sIAHNkJWsC/+2aS28TMRCA7/srfEyD6s7Dz94igUQP0FIqcd6GTbsijypdhPj3TBIUQh+SD5HBkn3NZGTvftrxfPZ4vBvqS9d9UxgZVDtftMt2qmartbq6/niqUP0OGjcXb8/VqwOb9107H+5fDgGA5t102i2HdT/th59Po0DDfnRvJPimX3RqNVOTh4d5P21v+7n8a/R4cr4Lbi7Xt/3QztXFcjrvl+3Qr5ajdft1+3vUNkZGCMFBdwrYXLfDNtl1f3c/qMmjzGO0PtslOw0aCZzz0bCX6Nh8/nR9M5qcKDVaKDyjk8O5WrSsHQEE3xxkU+2gbi4n+xko1hTIA1lit13PZH33fSHL30zjqlv3d123j362+A9du1ST5WrxJ+F+GI0BvEMXgXaZZ/D7ubzw2J9mnsxw9Hj2cviz4B9CxWtvfANL04wTAKJEgKgClAUg0kzG+2CdTLcEgDgRIK4AZQHI6hgCWECGMgAyiQCZClCuLxB4lsQecbu4/x0gmwiQrQAdAGSk0MQoi/EmHBegqNEAhUiRfBEAuUSAXAUoC0CkLTl2BiJxESXMJwLkK0BZADI6ImLAGKiMLiwkAhQqQFkAYg0uIBopYVgEQDERoFgBOgDIavYeonfk4LgAoTaWXTCeDZQAEEIaQAgVoCwASRsfAY2xZEMRACWaaKwmOhdAUr1YDAH7IkoYJpporCY6D0CsPQo+kj2UUcISTTRWE30IkOxUECEGD3JitbU1x9sDBYeE0oqZItp4TDTRWE10HoDkMJU5BhecKwOgRBON1UTn+gKhcdLIMwZXgonGRBON1UTnAYhkE42yPANcxh4o0URjNdF/A4QhyKmnvGw69lFGNCAm2lkfiwAo0URjNdF5ADLaB2nhpYqxKQKgRBON1UTnAchpa9DIV4idLWEPRIkmmqqJzgOQ3dxIjDFa44sw0ZRooqma6EOASBNbCyZ6MscWic6DIW/kVnQRACWaaKomOg9AdnMfyCBYw7YIgBJNNFUTnQcg1Mxe7rOSpzK+QIkmmqqJzgVQcMzIFuK/78J+ATgjW2MYNgAA",
 "alm_gal_ed259.txt": "H4sIAHNkJWsC/+2aS2sbMRCA7/srdHRcosyMXjO5GVJoDiVtEtrzxl0nS/0IzpbSf1/ZDo7JA3QIagXSwRfPDqPdD4/1zY7Hu6W+d91PhWJAtfNFu2ynarZaq6tv52fHCtVj1Lg5PztVb63gmk9dOx/uXg8BgObjdNoth3U/7Yc/z6NAw351H2Lwdb/o1GqmJvf3837a3vTzeNXo4eh0F9xcrG/6oZ2r8+V03i/boV8tR+v2x/Z70SEYtoYRqTsGbC7bYZvssr+9G9TkIdYxWp/skh077dgig8SPGC3N1dfL69HkSKnRQuEJHR3W6qwF7bwIuuYgm2oHdX0x2VegjA7ekWcP7Lb7maxvfy3i9jdlfOnW/W3X7aNfbP5z1y7VZLlaPCXcL9KWhdkHBNllnsHjfXnltj/PPJnh6OHk9fAXwb8jFm898Q0tTTNOIYgSCfKVoCwEGU3BEVsO1pRBkEkkKFSCshBkNXjwbMCEUAZBNpEgrgRlIohtzIoEiGUQ5BIJkkpQFoKc9gZtEOOtK4Mgn0YQQyUoC0GojfFCRBBgu7n/nqCQSBBWgrIQJBoFBOL+sBCCOJEgqgRl+g0KYC2zs6GQLiaJBJlK0AFBTrMT782TtXk/HxQcbtAULuMshpBIkK0EZSHIaGcCsCVPZZzFMNFJc3XSeQiy2hBZJkuujC6GiU6aq5POQ5DTCIEZHHMZUw1MdNJcnXQuglgMBY6jjTKmGpjopLk66Vz/g8RZwc0hr4zTPCY6aa5OOg9BqGOtsYOFgIV0sUQnLdVJ5yIo5iWOYw1XSBdLdNJSnfQhQah9PHIH48Dje3cxQGOjUGRfyFks0UlLddK5CArxBTOOg1UppIslOmmpTjoPQXZTLjEymjK6GCU6aalOOg9BTsfRvA8iwZcx1aBEJy3VSechyGt0LjpFtFDGVIMSnbRUJ52LIBcovt8h3pThgyjRSUt10nkIQm3jVJVjAVJIF0t00lKddB6CSBPxJjWZf9/F/gJxQ5IUMDYAAA==",
 "almbeidou24.txt": "H4sIAHNkJWsC/+3aTWsbMRAG4Pv+Ch0dQxWNRiNpcnNJoTmEtGlKe924m2SpP4KzpfTfd5yU1JTEK7AKOsi+GFb7peddeTW70+njR33puu9KKQiOVLtYtqt2rm7WG/X29PObc1RPrabN2emJeu0j6zbvu3Yx3L3cxhjTvJvPu9Ww6ef98OvfVkYbYxGBm6t+2an1jZrd3y/6eXvdL6T55OFouwaQQ2elqWztYnPdD+1Cna3mi37VDv16Ndm03x7bGc2eAiB655rLdnjc4GV/ezeo2YMcxGRz/LRB03z6eHk1mR0pNVkqOLZHuwdGNlrtjSMKzc7aqh3U1cXseW+KdZC9MTpsZpvbH0s5y+0OP3Sb/rbrntuhxui8lS805127UrPVevl3Kzt9QUCxmd2YP6f9QnfKUpg8HL+83DQ/RfTkdSpqmmmKvUu0p8PtpVf8iD15hjR7RxgMWDrYHhwDjNm7GCKBGbGX8wP2LH2/zx40yoFvf5Xg/xVUkr+v/pn8ZXCL3hfjb9P8Q/XP5h+DNcX4Y5p/rP6Z/FHLjYsrxt+l+XP1z+TvtHM2FuNPSf7RVP9M/qSt7LgYf5/mD9U/k7/XBtCXYE9pc7+Ih9s7Rtprbw3bEJPsKQJZYonkwfYIhvbaQ9Rg2WOkUfyA0hIZRy5+YIPFXPwx7eJ3NQD5AsBSSSomAJwWAKoByBUAo10IXE75x6iUAPgagFwBALlPwHL+AgCSAhBqAHIFQAqAcj9ZTgBsUgBiDUC+AER0UE4AMCkAXAOQKwBSAgSmcgLgUgLApgYgVwCkBmgcl4GfVgBie7C+FBEh7i8AuUCQ9vCfmL0JJId18MN/3kZ7r77GwH4E3nsjRaJgYeTKlzJSQUN/SMPHip8B32nLVNCwn1b9YVfxM+CTPPY3Bc370yo/TBU/C7688lHOnN+aNHxf8TPgG40+ljPs27Q3vjhU/Az4oIGwnGHfpr3uxbHiZ8HfzgTLwU9714u54mfAtzpYF/4r/G/CAPYh3i8AAA==",
 "alm01jan2020.txt": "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"
}
_BENCH = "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"

def _unpack(s):
    return _gz.decompress(_b64.b64decode(s)).decode("latin-1")

def almanac(name):
    """Almanac array by file name, e.g. almanac('almmops.txt')."""
    return read_yuma(_unpack(_ALM[name]))

def benchmark():
    """The 2006 AVIGA benchmark table (1080 runs)."""
    return pd.read_csv(_io.StringIO(_unpack(_BENCH)), dtype=str)


# ----------------------------------------------------------------------------
# Validation against the 2006 benchmark
# ----------------------------------------------------------------------------
def _setup(const, step):
    if const == "GPS24":
        alm = almanac("almmops.txt")
        return alm, 5.0, np.arange(0, 86400, step) + alm[0, 2]
    if const == "GALILEO":
        return walker(27, 3, 1, 29600318.0, 56.0), 10.0, np.arange(0, 2.33 * 86400, step)
    raise ValueError("const must be 'GPS24' or 'GALILEO'")

def run_validation(constellations=("GPS24",), step=600.0, max_runs=None, out_csv="validation_results.csv"):
    bench = benchmark()
    bench = bench[bench.mp != "A/6"]
    lat, lon = global_grid(5.0)
    rows = []
    for const in constellations:
        alm, mask, T = _setup(const, step)
        b = bench[bench.const == const]
        if max_runs:
            b = b.head(max_runs)
        t0 = _time.time()
        for i, (_, r) in enumerate(b.iterrows()):
            cfg = dict(gsl=r.gsl, val=float(r.val), ncrit=int(r.crit), mask=mask, gad=r.gad, aad=r.aad,
                       df=(r.gs == "DF"), mp_div=float(r.mp[2:]) if "/" in r.mp else 1.0)
            a = availability(alm, lat, lon, T, cfg)
            rows.append(dict(const=const, crit=r.crit, gsl=r.gsl, val=r.val, gad=r.gad, aad=r.aad, gs=r.gs,
                             mp=r.mp, availability_2006=r.avail, engine_grid_mean=100 * a.mean(),
                             engine_grid_min=100 * a.min(), engine_area_weighted=summarize(a, lat, "area")["mean"]))
            if i % 20 == 0 or i == len(b) - 1:
                print(f"{const}: {i + 1}/{len(b)} runs, {_time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df

def report(df):
    v = df.copy()
    ref = v["availability_2006"].astype(str).str.strip()
    v["ref"] = pd.to_numeric(ref.str.replace(",", "."), errors="coerce")
    v["cens"] = ref.str.startswith("<")
    v["thr"] = pd.to_numeric(ref.str.extract(r"<\s*([\d.]+)")[0], errors="coerce")
    v["err"] = v["engine_grid_mean"] - v["ref"]
    out = []
    for const, g in v.groupby("const"):
        for crit in sorted(g.crit.astype(str).unique(), key=int) + ["all"]:
            s = g if crit == "all" else g[g.crit.astype(str) == crit]
            n, c = s[s.ref.notna()], s[s.cens]
            out.append(dict(constellation=const, critical_sats=crit, numeric_runs=len(n),
                            median_abs_err=round(n.err.abs().median(), 2), mean_abs_err=round(n.err.abs().mean(), 2),
                            within_1pt=f"{100 * (n.err.abs() <= 1).mean():.0f}%",
                            within_5pt=f"{100 * (n.err.abs() <= 5).mean():.0f}%",
                            threshold_agree=f"{(c.engine_grid_mean < c.thr).sum()}/{len(c)}"))
    t = pd.DataFrame(out)
    print(t.to_string(index=False))
    return t


# ----------------------------------------------------------------------------
# Current constellations, service settings, global study, airport report
# ----------------------------------------------------------------------------
def constellations():
    gps, gal = almanac("alm_gps_ed259.txt"), almanac("alm_gal_ed259.txt")
    bds, gps31 = almanac("almbeidou24.txt"), almanac("alm01jan2020.txt")
    return {"GPS-24": gps, "GPS-31 (2020)": gps31, "Galileo-24": gal, "BDS-24": bds,
            "GPS+Galileo": [gps, gal], "GPS+Galileo+BDS": [gps, gal, bds]}

SERVICES = {   # settings, required availability
    "GAST-C":             (dict(gsl="C", val=10.0, lal=40.0, ncrit=99, gad="C", aad="A", df=False, mp_div=1), 0.9975),
    "GAST-D":             (dict(gsl="D", val=10.0, lal=17.0, ncrit=6,  gad="C", aad="A", df=False, mp_div=1), 0.9975),
    "GAST-E/F VAL 5.3 m": (dict(gsl="F", val=5.3, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
    "GAST-E/F VAL 3.3 m": (dict(gsl="F", val=3.3, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
    "GAST-E/F VAL 2.5 m": (dict(gsl="F", val=2.5, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
}

def run_global(sets=None, services=None, days=3.0, step=600.0, out_csv="global_results.csv"):
    C = constellations()
    lat, lon = global_grid(5.0, 85.0)
    T = np.arange(0, days * 86400, step)
    rows = []
    for s in sets or list(C):
        for v in services or list(SERVICES):
            cfg, req = SERVICES[v]
            a = availability(C[s], lat, lon, T, dict(cfg, mask=5.0))
            rows.append(dict(constellation=s, service=v, grid_mean=round(100 * a.mean(), 3),
                             grid_min=round(100 * a.min(), 3), pct_points_meeting_target=round(100 * (a >= req).mean(), 2)))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df

def airport_report(name, lat, lon, elevation_m=0.0, runway_heading_deg=100.0,
                   sets=("GPS-31 (2020)", "Galileo-24", "GPS+Galileo", "GPS+Galileo+BDS"), days=10.0, step=120.0):
    C = constellations()
    T = np.arange(0, days * 86400, step)
    rows = []
    for s in sets:
        row = {"constellation": s}
        for v, (cfg, req) in SERVICES.items():
            a = availability(C[s], np.array([lat]), np.array([lon]), T,
                             dict(cfg, mask=5.0, h=elevation_m, rwy_hdg=runway_heading_deg))[0]
            row[v] = f"{100 * a:.2f}%" + (" OK" if a >= req else "")
        rows.append(row)
    df = pd.DataFrame(rows).set_index("constellation")
    print(f"\n{name}  ({lat:.4f}, {lon:.4f}, {elevation_m:.0f} m, runway {runway_heading_deg:.0f} deg)")
    print("OK = meets the target (99.75% for GAST-C/D, 99.99% for GAST-E/F)\n")
    print(df.to_string())
    return df

print("GBAS engine loaded. Try:  df = run_validation(['GPS24'], max_runs=10); report(df)")
