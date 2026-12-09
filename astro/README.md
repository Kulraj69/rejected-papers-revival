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
| A4 | Evolution of the Radius Valley around Low-mass Stars from Kepler and K2 (Cloutier & Menou 2020, AJ 159, 211) | contested sign of the slope | **NULL (sign does not replicate); valley centre REPLICATES** | 2,518 confirmed transiting planets (1,857 FGK + 661 low-mass), Kepler + K2 + TESS (pscomppars, Dec 2026), no completeness correction, 300 bootstraps. Both methods first pass the FGK control: slope in period -0.10 +- 0.06 (gap) and -0.15 +- 0.04 (mixture), vs -0.11 +- 0.03 published. Low-mass stars (<4700 K, n = 661): -0.16 +- 0.09 (gap, 3% of bootstraps positive) and -0.19 +- 0.05 (mixture, 0% positive), vs the paper's +0.058 +- 0.022. Insolation slope for low-mass stars: +0.10 +- 0.05 (mixture), vs the paper's -0.060 +- 0.025. Valley centre at P = 10 d: 1.52 R_earth (gap) vs the paper's 1.54 +- 0.16, below the FGK 1.77 |
| A4b | Extension: Gaia DR3 radii and K vs M split | new | **NULL holds** | Rescaling planet radii by Gaia DR3 FLAME stellar radii (median ratio to archive radii 1.09 for low-mass hosts): low-mass mixture slope -0.23 +- 0.07 (n = 460). K dwarfs -0.27 +- 0.10, M dwarfs -0.14 +- 0.08 (mixture). Mixture valley centre falls with temperature: FGK 1.71, K 1.65, M 1.53 R_earth |
| A5 | KIC 8462852 Faded Throughout the Kepler Mission (Montet & Simon 2016, ApJL 830, L39) | contested (systematics; DASCH century dimming disputed by Hippke et al. 2016, 2017) | **REPLICATES** | 53 calibrated Kepler FFIs, only a 181-row band read from each (range requests), 81 comparison stars across 4 roll orientations. Fading before BKJD 1100: 0.43 +- 0.10 %/yr (paper 0.341 +- 0.041). Piecewise fit: knees at BKJD 1150 and 1280, fast drop 2.2% (paper ~2.5% over ~200 d), total 3.1% (paper ~3%). Each orientation on its own: drops of 2.7%, 2.7%, 2.7%, 3.2% at 4.8 to 21.6 sigma |
| A5b | Extension: comparison stars, apertures, dips | new | **REPLICATES** | 2 of 81 comparison stars show a 2%+ drop, but at only 2.5 and 1.8 sigma; none has a 2%+ drop at the target's weakest significance. The Kepler-era rate is 2.6 sigma above Schaefer's DASCH rate (0.152 %/yr). 7x7 / 11x11 apertures: 0.55 +- 0.17 and 0.40 +- 0.08 %/yr, total 3.1% and 3.0%. No FFI falls inside a dip (checked against PDCSAP), so the dips do not drive the trend |
| A6 | Kepler-1708 b-i, full photodynamical fit on CPU (Kipping et al. 2022 vs Heller & Hippke 2024) | contested | **NULL: data prefer no moon under these priors** | Pandora (the model Heller & Hippke used) with its own nested sampler, default moon priors, 988 points over 2 transits. 2 ln B (moon vs planet only) = -4.71 +- 0.17 (biweight, 4 T14 window), -1.54 +- 0.29 (3 T14), -5.56 +- 0.14 (6 T14 window, 1.5 T14 mask), -1.62 +- 0.22 (no red-noise inflation of the errors); cosine detrending CAPPED at 25 min without converging, interim range -3.6 to -2.5. Kipping 2022 reported +4.95; Heller & Hippke -4 to +2.8. Every variant sits inside or below the Heller & Hippke range |
| A6b | What the moon model finds | new | **NUANCE** | The best planet+moon fit still lands on a ~2.8-3.4 R_earth moon (claimed 2.6) and improves chi^2 by 13 to 32 split across both transits (10.2 and 11.6 at the default detrending); most of the gain comes from small shape changes inside and at the edges of the planet transits, not from a separate dip outside them. Pandora's epoch jackknife (needs >= 18 without the best transit) fails in every variant. Without red-noise inflation the quick-look test gives dlnZ = +2.05, but the full fit still gives 2 ln B = -1.62. It is not enough to pay the Occam cost of the moon parameters under these priors. Priors differ from Kipping's, which moves ln B by a few units, so this narrows the dispute rather than settling it |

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
- A4: cuts 0.7 < R < 4 R_earth, 0.5 < P < 100 d, radius error < 20%, transiting. Gap method: the line
  log R = m log P + c whose 0.04 dex band is emptiest relative to two flanking bands 0.12 dex away
  (an earlier version without the flank contrast failed the FGK control and was discarded). Mixture
  method: 4 period (or insolation) quantile bins, 2-component Gaussian mixture on log R, valley =
  density minimum between the components, line through the 4 bin valleys. The gap method is
  unstable in insolation space for the low-mass sample (the line runs to the grid edge), so only the
  mixture number is quoted there. CM2020 used completeness-corrected occurrence rates on Kepler + K2
  candidates; this uses raw confirmed planets including TESS, so detection bias is not removed.
- A5: photometry is a 9x9 box with a 15-21 px box-annulus background; the target is located by the
  brightest pixel within 8 px of the WCS position (the FFI WCS is off by up to ~4 px). Each image is
  divided by the median of the season's comparison stars (each normalised to its own season median),
  then log flux = per-season offset + piecewise linear trend, knots on a 10-day grid. The 8 Q0
  commissioning FFIs (1.1 days) are merged into one epoch. Comparison stars exist in one season each,
  so their statistics use ~13 epochs and are noisier than the target's 4-season fit.
- A6: wotan detrending via `pandoramoon.prepare_lightcurve`, errors = scatter x red-noise factor beta
  (1.09-1.41) unless noted, 5x supersampling of the 30-min cadence, medium accuracy (ln Z +- 0.2).
  Heller & Hippke used UltraNest; it does not build on this box (no Python headers), so Pandora's own
  nested sampler is used. A cosine-detrended variant was capped at 25 minutes wall time on 8 cores: the sampler kept doubling its chain length (64 -> 128 -> 256 steps) because its convergence checks disagreed, which is the multimodal moon posterior. The planet-only evidence had converged (ln Z = -480.458 +- 0.022); the moon evidence was still moving between -482.25 and -481.69. The other four variants took 1.7 to 13.3 minutes each.
- Seeds: RF seeds 0, 1, 2; CV seed 0; peas seed 0; exomoon seeds 0 (1708) and 1 (1625); valley seeds 0-3, 10, 11
  (bootstrap) and 0..299 (mixtures); Boyajian seed 0 (deterministic); moon fits seed 42.

## Figures
- `figures/autovetter.png`: feature importance, error vs period
- `figures/peas.png`: adjacent radii, three null distributions vs observed r
- `figures/exomoon.png`: transits with the best extra dip, injection distributions (W = 1.5 d)
- `figures/exomoon_W1.0.png`, `figures/exomoon_W2.0.png`: window robustness
- `figures/valley.png`: FGK vs low-mass planets in period and insolation, gap-method lines
- `figures/boyajian.png`: KIC 8462852 FFI light curve with piecewise fit; comparison-star fading rates
- `figures/moonfit_1708.png`: Kepler-1708 b transits with planet-only and planet+moon best fits; 2 ln B by variant vs published values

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
python fetch_gaia.py                 # Gaia DR3 radii for planet hosts (ESA TAP), ~30 s
python valley_repro.py               # A4, ~13 min on 8 cores -> valley_results.json
python fetch_ffi_boyajian.py         # 53 FFI bands from MAST via range requests, ~45 MB, ~10 min
python boyajian_repro.py             # A5, ~10 s -> boyajian_results.json
for v in default win3 win6 nobeta; do python moonfit_1708.py $v; done   # A6, 2-13 min each
timeout 1500 python moonfit_1708.py cosine   # capped at 25 min
python moonfit_summary.py            # -> moonfit_1708_results.json, figures/moonfit_1708.png
```
`fetch_data.sh` also needs: `curl -s "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,gaia_dr3_id,disc_facility,pl_orbper,pl_rade,pl_radeerr1,pl_radeerr2,pl_ratror,pl_ratrorerr1,pl_insol,st_teff,st_mass,st_rad,st_raderr1,st_raderr2,sy_pnum+from+pscomppars+where+tran_flag=1&format=csv" -o data/pscomppars_transit.csv` (now in `fetch_data.sh`).
Archive tables change over time (the cumulative KOI table is updated), so A1c and A2 counts may
drift slightly on a fresh download. Results here are from the Dec 9, 2026 download.

## Next candidates
- Flare-rate saturation with rotation from Kepler/TESS light curves.
- A4 upgrade: injection-recovery completeness for the low-mass sample, to test whether detection bias can flip the slope sign.
- A6 upgrade: Kepler-1708 with Kipping's own priors and detrendings, high accuracy, and an injection set of planet-only fits through the full Bayesian pipeline.

## Data store
Raw downloads, derived files and fit outputs are kept outside this public repo in `/workspace/astro-data/` (see
`datastore/README.md` and `datastore/MANIFEST.csv`: source, query, date, size, rows, checksum, which experiment uses it).
`datastore/scripts/fetch_all.py` re-pulls the NASA Exoplanet Archive tables (pscomppars, ps, cumulative KOI, DR25 KOI/TCE/stellar, TOI, K2, names)
and the Gaia DR3 crossmatch of Kepler KOI hosts, and rebuilds the manifest. It is idempotent: existing files are skipped unless `--refresh`.
