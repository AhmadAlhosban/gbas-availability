"""
Global availability with current constellations (paper Section 3.3-3.4).

Notebook:  from global_study import run_global; df = run_global()
CLI:       python global_study.py
"""
import argparse
import numpy as np
import pandas as pd
from gbas_engine import availability, global_grid
from scenarios import SERVICES, constellations


def run_global(sets=None, services=None, days=3.0, step=600.0, out_csv="global_results.csv"):
    C = constellations()
    sets = sets or list(C)
    services = services or list(SERVICES)
    lat, lon = global_grid(5.0, 85.0)
    T = np.arange(0, days * 86400, step)
    rows = []
    for s in sets:
        for v in services:
            cfg, req = SERVICES[v]
            a = availability(C[s], lat, lon, T, dict(cfg, mask=5.0))
            rows.append(dict(constellation=s, service=v, grid_mean=100 * a.mean(), grid_min=100 * a.min(),
                             share_of_points_meeting_target=100 * (a >= req).mean()))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=float, default=3.0)
    p.add_argument("--step", type=float, default=600.0)
    args, _ = p.parse_known_args()
    run_global(days=args.days, step=args.step)
