#!/usr/bin/env bash
# Downloads the public NASA Exoplanet Archive tables used by the astro replications.
# Free, no account needed. Run from the astro/ directory.
set -euo pipefail
mkdir -p data
TAP="https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
curl -s "$TAP?query=select+*+from+q1_q17_dr24_tce&format=csv" -o data/dr24_tce.csv
curl -s "$TAP?query=select+*+from+cumulative&format=csv" -o data/koi_cumulative.csv
wc -l data/*.csv
