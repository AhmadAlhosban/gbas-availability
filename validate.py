"""
Validate the GBAS availability engine against the 2006 AVIGA benchmark.

Works the same way in Google Colab / Jupyter, on GitHub Actions and on the command line.

Notebook / Colab:
    from validate import run_validation
    df = run_validation(["GPS24"])            # or ["GPS24", "GALILEO"]

Command line:
    python validate.py --const GPS24 GALILEO
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from gbas_engine import (almanac_path, availability, global_grid, read_yuma,
                         summarize, walker)

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmark_2006.csv")


def setup(const, step=600.0):
    """Almanac, elevation mask and epochs used for one benchmark constellation."""
    if const == "GPS24":
        alm = read_yuma(almanac_path("almmops.txt"))      # DO-229 week-703 almanac, as in 2006
        return alm, 5.0, np.arange(0, 86400, step) + alm[0, 2]
    if const == "GALILEO":
        alm = walker(27, 3, 1, 29600318.0, 56.0)            # Walker 27/3/1, ESA Phase B2 definition
        return alm, 10.0, np.arange(0, 2.33 * 86400, step)
    raise ValueError(f"{const}: the GPS29 almanac of Feb 2006 is not available; use GPS24 or GALILEO")


def run_validation(constellations=("GPS24", "GALILEO"), step=600.0, max_runs=None,
                   out_csv="validation_results.csv", verbose=True):
    """Re-run the 2006 benchmark cases and return a DataFrame (also saved to out_csv)."""
    bench = pd.read_csv(BENCH, dtype=str)
    bench = bench[bench.mp != "A/6"]                      # the paper uses A, A/2, A/4, A/10
    lat, lon = global_grid(5.0)
    rows = []
    for const in constellations:
        alm, mask, T = setup(const, step)
        b = bench[bench.const == const]
        if max_runs:
            b = b.head(max_runs)
        t0 = time.time()
        for i, (_, r) in enumerate(b.iterrows()):
            cfg = dict(gsl=r.gsl, val=float(r.val), ncrit=int(r.crit), mask=mask,
                       gad=r.gad, aad=r.aad, df=(r.gs == "DF"),
                       mp_div=float(r.mp[2:]) if "/" in r.mp else 1.0)
            a = availability(alm, lat, lon, T, cfg)
            s = summarize(a, lat)
            rows.append(dict(const=const, crit=r.crit, gsl=r.gsl, val=r.val, gad=r.gad, aad=r.aad,
                             gs=r.gs, mp=r.mp, availability_2006=r.avail,
                             engine_grid_mean=s["mean"], engine_grid_min=s["min"],
                             engine_area_weighted=summarize(a, lat, "area")["mean"]))
            if verbose and (i % 20 == 0 or i == len(b) - 1):
                print(f"{const}: {i + 1}/{len(b)} runs, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--const", nargs="+", default=["GPS24", "GALILEO"], choices=["GPS24", "GALILEO"])
    p.add_argument("--step", type=float, default=600.0, help="time step in seconds")
    p.add_argument("--max-runs", type=int, default=None, help="quick test: only the first N runs")
    p.add_argument("--out", default="validation_results.csv")
    args, _unknown = p.parse_known_args()   # ignores the '-f kernel.json' that Jupyter/Colab adds
    run_validation(args.const, args.step, args.max_runs, args.out)
