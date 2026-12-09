# Astrophysics: contested exoplanet claims, re-run on free NASA data

Same rules as the ICLR section: one claim per paper, CPU only, fixed seeds, numbers as they came
out. Data is public and free: NASA Exoplanet Archive (TAP) and Kepler light curves from MAST.
Why these papers: see `DECISIONS.md`.

## Results (as of Dec 9, 2026)

| # | Paper | Status | Result | Key numbers |
|---|-------|--------|--------|-------------|
| A1 | Automatic Classification of Kepler Planetary Transit Candidates (McCauliff et al. 2015, ApJ 806, 6) | superseded by deep-learning vetters, little follow-up | **REPLICATES (planet vs rest), NULL (3-class)** | DR24, 15,737 labelled TCEs, 89 pipeline attributes, random forest 1,000 trees, OOB, 3 seeds: planet-vs-rest error 2.94-2.99% (paper 2.81%), PC recall 0.933-0.935, precision 0.937. 3-class error 11.4-11.5% (paper 5.85%): public attributes do not separate eclipsing binaries from noise as well as the paper's set |
| A1b | Extension: how small can the vetter be? | new | **NUANCE** | 5-fold CV, planet-vs-rest error: logistic regression on log-scaled attributes 3.71%, RF 100 trees 3.11%, depth-4 tree 7.33%, RF on top-5 attributes 8.31%. A linear model gets within 1 point of the forest |
| A1c | Extension: error by period and out-of-sample check | new | **DEGRADES** | Planet-vs-rest error rises from 1.7% (P 0.5-3 d) to 8.0% (P 100-300 d). On 600 unlabelled DR24 TCEs later dispositioned in the cumulative KOI table (17 confirmed, 583 false positives) the forest scores 0.965 accuracy, below the 0.972 all-false-positive baseline; it recovers 12 of 17 confirmed planets |
| A2 | On the Patterns Observed in Kepler Multi-planet Systems (Zhu 2020, AJ 159, 188) | contested (Weiss & Petigura 2020) | **REPLICATES the number, NOT the conclusion** | 1,320 KOIs in 536 systems, 784 adjacent pairs. Observed r(log R_j, log R_j+1) = 0.601 (95% CI 0.538-0.663; Weiss 2018 had 0.65 on CKS). Zhu's S/N-resampling null gives r = 0.474 +- 0.027 (paper ~0.50), so detection bias explains ~79% of r. But the observed r sits 4.7 sd above that null (0 of 2,000 sims reach it) |
| A2b | Extension: control for each planet's detection limit | new | **NUANCE** | Neighbours' radius detection limits correlate at r = 0.925. Partial correlation of neighbour radii after regressing out both limits: 0.360 (95% CI 0.283-0.441). A detectability-aware radius shuffle gives only r = 0.123 +- 0.035. A real, weaker size correlation survives the bias |
| A3 | Kepler-1708 b-i exomoon candidate (Kipping et al. 2022, Nat Astron), simplified | contested (Heller & Hippke 2024) | **WEAK SIGNAL, FPP higher than claimed** | Kepler PDCSAP, 2 transits. Best extra dip: 410 ppm (claimed moon ~455 ppm), delta chi^2 = 50.8. 39 of 1,000 planet-only injections reach it: FPP 3.9% (paper 1.0%, Heller & Hippke 1.6%). Window half-width 1.0 / 2.0 d: FPP 1.7% / 3.7% (300 injections each) |
| A3b | Kepler-1625 b-i, Kepler data only (Teachey & Kipping 2018), simplified | contested (Heller & Hippke 2024) | **NULL in Kepler data** | 3 transits. Best extra dip 277 ppm, delta chi^2 = 19.6, FPP 20.0% (200/1,000; Heller & Hippke 10.9%). FPP swings from 4.7% to 41.7% as the search window goes from 1.0 to 2.0 d: the result depends on analysis choices, which is the core of the dispute |
| A3c | Extension: what would a real moon of the claimed size look like? | new | **SPLIT** | Inject planet + moon of the claimed size at random offsets, 333 trials each. Kepler-1708: the real delta chi^2 sits at the 57th percentile of moon injections, so the data look like a real moon about as much as like noise. Kepler-1625: only 11% of moon injections are as weak as the real data; a 4 Earth-radius moon would usually show up more strongly |

## Method notes
- A1: features are every numeric pipeline column in `q1_q17_dr24_tce` except identifiers, sky
  position, epochs, `tce_nkoi` (leaks vetting outcome) and `av_*` (autovetter outputs). Missing
  values filled with column medians. The paper used 15,000 trees; 1,000 is stable to the third
  decimal here (100 trees: 3.11%). The archive's own autovetter predictions on the training rows
  show 2.66% overall error, but those are not documented as out-of-bag, so they are reported in
  the JSON and not used as the comparison.
- A2: transit S/N scales with R^2 at fixed star and period, so a planet's radius detection limit
  is R * sqrt(10 / S/N). Zhu's null keeps each planet's star and period and redraws S/N from the
  pooled distribution. KOI table radii are noisier than CKS radii, which should lower r a bit.
- A3: not the photodynamical fit. Per transit: quadratic detrend over +-6 d with the search window
  masked, joint batman planet fit (free mid-times), then a box dip with the planet's duration,
  shared depth, free offset within +-W d in each transit. The same code runs on planet-only and
  planet+moon injections placed at random out-of-transit times in the same light curve.
  Quadratic limb darkening fixed at (0.40, 0.25). The best Kepler-1708 dip in transit 1 overlaps
  the planet's ingress, as can happen for a moon close to the planet.
- Seeds: RF seeds 0, 1, 2; CV seed 0; peas seed 0; exomoon seeds 0 (1708) and 1 (1625).

## Figures
- `figures/autovetter.png`: feature importance, error vs period
- `figures/peas.png`: adjacent radii, three null distributions vs observed r
- `figures/exomoon.png`: transits with the best extra dip, injection distributions (W = 1.5 d)
- `figures/exomoon_W1.0.png`, `figures/exomoon_W2.0.png`: window robustness

## Exact commands (run from `astro/`)
```
python3 -m venv ~/venv-astro && . ~/venv-astro/bin/activate
pip install -r requirements.txt
./fetch_data.sh                      # Exoplanet Archive tables, ~35 MB
python fetch_lightcurves.py          # Kepler-1708, Kepler-1625 from MAST, ~30 MB
python autovetter_repro.py           # A1, ~80 s on 8 cores -> autovetter_results.json
python peas_repro.py                 # A2, ~5 s             -> peas_results.json
python exomoon_repro.py 1000         # A3, ~150 s           -> exomoon_results.json
MOON_W=1.0 python exomoon_repro.py 300   # -> exomoon_results_W1.0.json
MOON_W=2.0 python exomoon_repro.py 300   # -> exomoon_results_W2.0.json
```
Archive tables change over time (the cumulative KOI table is updated), so A1c and A2 counts may
drift slightly on a fresh download. Results here are from the Dec 9, 2026 download.

## Next candidates
- Cloutier & Menou 2020: radius-valley slope around low-mass stars.
- Montet & Simon 2016 / Hippke et al. 2017: long-term dimming of KIC 8462852 from Kepler FFIs.
- Flare-rate saturation with rotation from Kepler/TESS light curves.
- A3 upgrade: full photodynamical fit for the Kepler-1708 transits on CPU (pandora-moon or LUNA-style), to compare Bayes factors directly.
