# GBAS availability engine, version 2

Code and results for: *Effect of Dual-Frequency Error Models on Predicted Multi-Constellation GBAS Availability: An Open-Source Assessment* (A. Alhosban, Amman Arab University).

## What changed from version 1

- Published dual-frequency error models (divergence-free and ionosphere-free) replace the 2006 assumption that a second frequency halves the noise. The 2006 model is kept as `Legacy-2006` for comparison.
- The fault-free multiplier is 5.847 for four reference receivers in all published models.
- Each constellation has its own receiver-clock state.
- One run gives availability at every vertical alert limit.
- The rank-one satellite removal is tested against direct re-computation.

## Files

| File | Purpose |
| --- | --- |
| `dfmc_engine.py` | Engine and error models |
| `run_study.py` | Global, step-by-step, airport and external-case runs |
| `sens.py` | Sensitivity cases |
| `crossover.py`, `cross_tab.py` | Satellite losses, break-even numbers and switching rules |
| `pairs.py`, `cross_check.py` | Exhaustive pair test and independent checks |
| `airports.py` | The 33 airports |
| `test_engine.py`, `check_h1.py` | Verification |
| `tables.py`, `figs.py` | Summary tables and figures |
| `gbas_engine.py`, `validate.py`, `analyze.py`, `benchmark_2006.csv` | Version 1 engine and reproduction of the 2006 simulations |
| `almanacs/` | Input almanacs (see `almanacs/NOTICE.txt`) |
| `results/` | Results used in the paper |

## Run

    pip install -r requirements.txt
    python test_engine.py
    python run_study.py steps
    python airports.py
    python crossover.py && python cross_tab.py
    python cross_check.py
    python pairs.py
    python run_study.py external
    python run_study.py global
    python sens.py
    mkdir -p fig && python tables.py && python figs.py
    python validate.py && python analyze.py

The global run takes about 30 minutes and the 2006 reproduction about 75 minutes on two cores.

`results/crossover.npz` is too large for GitHub and is not included. `python crossover.py` recreates it in about 4 minutes; `cross_tab.py`, `cross_check.py` and `figs.py` need it.
