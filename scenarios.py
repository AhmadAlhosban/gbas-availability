"""Constellation sets and service settings used in Section 3 (Results) of the paper."""
from gbas_engine import almanac_path, read_yuma

def constellations():
    a = lambda f: read_yuma(almanac_path(f))
    gps, gal, bds, gps31 = a("alm_gps_ed259.txt"), a("alm_gal_ed259.txt"), a("almbeidou24.txt"), a("alm01jan2020.txt")
    return {"GPS-24": gps, "GPS-31 (2020)": gps31, "Galileo-24": gal, "BDS-24": bds,
            "GPS+Galileo": [gps, gal], "GPS+Galileo+BDS": [gps, gal, bds]}

# required availability per service setting
SERVICES = {
    "GAST-C":            (dict(gsl="C", val=10.0, lal=40.0, ncrit=99, gad="C", aad="A", df=False, mp_div=1), 0.9975),
    "GAST-D":            (dict(gsl="D", val=10.0, lal=17.0, ncrit=6,  gad="C", aad="A", df=False, mp_div=1), 0.9975),
    "GAST-E/F VAL 5.3 m": (dict(gsl="F", val=5.3, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
    "GAST-E/F VAL 3.3 m": (dict(gsl="F", val=3.3, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
    "GAST-E/F VAL 2.5 m": (dict(gsl="F", val=2.5, lal=17.0, ncrit=2, gad="C", aad="B", df=True, mp_div=2), 0.9999),
}
