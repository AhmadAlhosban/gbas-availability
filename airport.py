"""
Per-runway GBAS availability report (paper Section 3.5).

Notebook:
    from airport import airport_report
    airport_report("Amman OJAI", lat=31.72, lon=35.99, elevation_m=722, runway_heading_deg=100)

CLI:
    python airport.py --name "Amman OJAI" --lat 31.72 --lon 35.99 --elev 722 --heading 100
"""
import argparse
import numpy as np
import pandas as pd
from gbas_engine import availability
from scenarios import SERVICES, constellations


def airport_report(name, lat, lon, elevation_m=0.0, runway_heading_deg=100.0,
                   sets=("GPS-31 (2020)", "Galileo-24", "GPS+Galileo", "GPS+Galileo+BDS"),
                   days=10.0, step=120.0):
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="Airport")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--elev", type=float, default=0.0)
    p.add_argument("--heading", type=float, default=100.0)
    args, _ = p.parse_known_args()
    airport_report(args.name, args.lat, args.lon, args.elev, args.heading)
