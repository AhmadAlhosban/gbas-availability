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
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ALMANAC_DIR = os.path.join(HERE, "almanacs")


def almanac_path(name):
    """Full path of an almanac file (e.g. 'almmops.txt').

    Looks in ./almanacs first. If that folder is missing (GitHub's web upload cannot
    unzip), it unpacks any almanacs*.zip found next to this file, then looks again."""
    path = os.path.join(ALMANAC_DIR, name)
    if os.path.exists(path):
        return path
    import glob, zipfile
    for z in sorted(glob.glob(os.path.join(HERE, "almanacs*.zip"))):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                if member.startswith("almanacs/") and member.endswith(".txt"):
                    zf.extract(member, HERE)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} not found: put the 'almanacs' folder or almanacs.zip next to gbas_engine.py")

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
def read_yuma(path):
    """Read a YUMA almanac file -> array rows:
    [prn, ecc, toa, incl, rora, sqrtA, raan0, argp, M0, af0, af1, week]"""
    keys = {"ID": 0, "Eccentricity": 1, "Time of Applicability": 2, "Orbital Inclination": 3,
            "Rate of Right Ascen": 4, "SQRT(A)": 5, "Right Ascen at": 6,
            "Argument of Perigee": 7, "Mean Anom": 8, "Af0": 9, "Af1": 10, "week": 11}
    rows, cur = [], None
    for line in open(path, encoding="latin-1"):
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
