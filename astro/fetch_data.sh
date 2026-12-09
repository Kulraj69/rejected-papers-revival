#!/usr/bin/env bash
# Downloads the public NASA Exoplanet Archive tables used by the astro replications.
# Free, no account needed. Run from the astro/ directory.
set -euo pipefail
mkdir -p data
TAP="https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
curl -s "$TAP?query=select+*+from+q1_q17_dr24_tce&format=csv" -o data/dr24_tce.csv
curl -s "$TAP?query=select+*+from+cumulative&format=csv" -o data/koi_cumulative.csv
wc -l data/*.csv
curl -s "$TAP?query=select+pl_name,hostname,gaia_dr3_id,disc_facility,pl_orbper,pl_rade,pl_radeerr1,pl_radeerr2,pl_ratror,pl_ratrorerr1,pl_insol,st_teff,st_mass,st_rad,st_raderr1,st_raderr2,sy_pnum+from+pscomppars+where+tran_flag=1&format=csv" -o data/pscomppars_transit.csv
