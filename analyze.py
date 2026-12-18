"""
Agreement statistics between the engine and the 2006 benchmark.

Notebook / Colab:
    from analyze import report
    report("validation_results.csv")      # or pass the DataFrame from run_validation

Command line:
    python analyze.py --file validation_results.csv
"""
import argparse

import pandas as pd


def _prepare(v):
    v = v.copy()
    ref = v["availability_2006"].astype(str).str.strip()
    v["ref"] = pd.to_numeric(ref.str.replace(",", "."), errors="coerce")
    v["censored"] = ref.str.startswith("<")
    v["threshold"] = pd.to_numeric(ref.str.extract(r"<\s*([\d.]+)")[0], errors="coerce")
    v["err"] = v["engine_grid_mean"] - v["ref"]
    return v


def report(data="validation_results.csv"):
    v = pd.read_csv(data, dtype={"availability_2006": str, "crit": str, "val": str}) \
        if isinstance(data, str) else data.astype({"availability_2006": str, "crit": str, "val": str})
    v = _prepare(v)
    out = []
    for const, g in v.groupby("const"):
        for crit in sorted(g.crit.unique(), key=int) + ["all"]:
            s = g if crit == "all" else g[g.crit == crit]
            n = s[s.ref.notna()]
            c = s[s.censored]
            out.append(dict(constellation=const, critical_sats=crit, numeric_runs=len(n),
                            median_abs_err=round(n.err.abs().median(), 2),
                            mean_abs_err=round(n.err.abs().mean(), 2),
                            within_1pt=f"{100 * (n.err.abs() <= 1).mean():.0f}%",
                            within_5pt=f"{100 * (n.err.abs() <= 5).mean():.0f}%",
                            threshold_agree=f"{(c.engine_grid_mean < c.threshold).sum()}/{len(c)}"))
    table = pd.DataFrame(out)
    print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="validation_results.csv")
    args, _unknown = p.parse_known_args()
    report(args.file)
