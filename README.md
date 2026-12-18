# GBAS availability engine

Independent GBAS (Ground-Based Augmentation System) availability engine written from
RTCA DO-245A and ICAO Annex 10, validated against 2006 AVIGA (Thales) reference simulations.

Author: Dr Ahmad Alhosban, Amman Arab University.

## Files

| File | What it does |
| --- | --- |
| `gbas_engine.py` | The engine: almanacs, error model, protection levels, critical satellites, availability |
| `validate.py` | Re-runs the 2006 benchmark (`benchmark_2006.csv`) |
| `analyze.py` | Agreement statistics (Table 4 of the paper) |
| `global_study.py` | Global availability with current constellations |
| `airport.py` | Availability report for one runway |
| `scenarios.py` | Constellation sets and service settings used in the paper |
| `almanacs/` | Almanac files (from Stanford MAAST, see `almanacs/NOTICE.txt`) |

## Run in Google Colab

Cell 1 - get the code (replace YOUR-USER with your GitHub user name):

    !git clone https://github.com/YOUR-USER/gbas-availability.git
    %cd gbas-availability
    !pip install -q -r requirements.txt

Cell 2 - quick test (about 1 minute):

    from validate import run_validation
    from analyze import report
    df = run_validation(["GPS24"], max_runs=10)
    report(df)

Cell 3 - full validation (about 25 min for GPS24, about 50 min for GALILEO):

    df = run_validation(["GPS24", "GALILEO"])
    report(df)

Cell 4 - one airport:

    from airport import airport_report
    airport_report("Amman OJAI", lat=31.72, lon=35.99, elevation_m=722, runway_heading_deg=100)

Cell 5 - global study with current constellations (about 10 min):

    from global_study import run_global
    run_global()

Call the functions as above in a notebook. Do not paste the scripts into a cell and run them:
Colab passes its own `-f` argument to scripts, which caused the earlier `val_-f.csv` error.

## Command line

    pip install -r requirements.txt
    python validate.py --const GPS24 --max-runs 10
    python analyze.py --file validation_results.csv
    python airport.py --name "Amman OJAI" --lat 31.72 --lon 35.99 --elev 722
