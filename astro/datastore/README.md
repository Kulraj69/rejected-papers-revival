# astro-data

Local store for the public astronomy data behind the `rejected-papers-revival` astro section (A1 to A6) and the
next replications. Kept outside the repo because the repo is public. Rebuilt and verified by `scripts/fetch_all.py`.

```
raw/exoplanet_archive/   NASA Exoplanet Archive TAP tables (current pulls) + snapshots_2026-12-09_paper_runs/ (frozen inputs of A1, A2)
raw/mast/kepler_lc/      Kepler long-cadence light curves (lightkurve cache, mastDownload/)
raw/mast/kepler_ffi_cutouts/  181-row bands of 53 Kepler full-frame images around KIC 8462852 (npz), not the 408 MB originals
raw/gaia/                Gaia DR3 queries (planet-host radii, KOI host crossmatch)
derived/                 files computed from raw (stitched light curves, A4 planet subset)
results/                 json results, figures, Pandora fit outputs (hardlinked with the repo copies; no extra space)
scripts/fetch_all.py     idempotent re-pull + manifest rebuild
scratch/                 small leftovers, kept rather than deleted
```

The repo's `astro/data/` is a set of symlinks into this store, so the replication scripts run unchanged.
`python scripts/fetch_all.py` skips tables that exist; `--refresh` re-pulls them; `--no-fetch` only rebuilds the manifest.
Archive tables change over time: the files in `snapshots_2026-12-09_paper_runs/` are the exact inputs of the published
A1/A2 numbers, so do not overwrite them. Hardlinks under `results/` break if git rewrites the repo copy; rerun the
hardlink step or copy the new file in. New downloads are capped at 5 GB per run.

## Datasets (generated from MANIFEST.csv)

| path | source | date pulled | size | files | rows | used by | sha256 (first 12) |
|---|---|---|---|---|---|---|---|
| `derived/kepler_lc_npy` | derived from raw/mast/kepler_lc | 2026-12-09 07:13 UTC | 2.3 MB | 2 |  | A3, A3b, A6 | `40cbbc376797` |
| `derived/pscomppars_transit.csv` | NASA Exoplanet Archive TAP | 2026-12-09 07:24 UTC | 1.0 MB | 1 | 4831 | A4, A4b | `3b7556a6d2c4` |
| `raw/exoplanet_archive/cumulative_koi.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:47 UTC | 11.8 MB | 1 | 9564 | A2 (peas in a pod), A3, A1c | `a85348f20082` |
| `raw/exoplanet_archive/k2names.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:50 UTC | 0.0 MB | 1 | 584 | name lookup | `0db74d873a98` |
| `raw/exoplanet_archive/k2pandc.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:49 UTC | 14.7 MB | 1 | 4086 | future: K2 radius valley / occurrence | `957b9e9c56d6` |
| `raw/exoplanet_archive/keplernames.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:50 UTC | 0.1 MB | 1 | 2818 | name lookup | `ac644cb94022` |
| `raw/exoplanet_archive/ps.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:47 UTC | 139.8 MB | 1 | 40432 | future: radius valley, mass-radius, period ratios | `17cbe42ca23e` |
| `raw/exoplanet_archive/pscomppars.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:47 UTC | 83.3 MB | 1 | 6476 | A4 (radius valley), A2 context | `7ffe6481d998` |
| `raw/exoplanet_archive/q1_q17_dr24_tce.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:48 UTC | 22.5 MB | 1 | 20367 | A1 (autovetter) | `7303abe76f10` |
| `raw/exoplanet_archive/q1_q17_dr25_koi.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:48 UTC | 10.3 MB | 1 | 8054 | future: DR25 vetting, A1 follow-up | `eecf21bda81a` |
| `raw/exoplanet_archive/q1_q17_dr25_ks.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:49 UTC | 130.3 MB | 1 | 200038 | future: Kepler stellar properties | `0c53b3021293` |
| `raw/exoplanet_archive/q1_q17_dr25_sup_koi.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:48 UTC | 5.5 MB | 1 | 9564 | future: DR25 vetting, A1 follow-up | `88b18dc805ac` |
| `raw/exoplanet_archive/q1_q17_dr25_sup_ks.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:49 UTC | 76.2 MB | 1 | 197096 | future: Kepler stellar properties, Gaia-based radii | `360c130fd03b` |
| `raw/exoplanet_archive/q1_q17_dr25_tce.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:48 UTC | 40.5 MB | 1 | 34032 | future: A1 on DR25 | `a731be7251ee` |
| `raw/exoplanet_archive/snapshots_2026-12-09_paper_runs` | NASA Exoplanet Archive TAP | 2026-12-09 07:01 UTC | 34.4 MB | 2 |  | A1, A1b, A1c, A2, A2b (frozen copies the published numbers came from) | `a294164b5be3` |
| `raw/exoplanet_archive/stellarhosts.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:50 UTC | 53.7 MB | 1 | 48176 | future: host properties | `1b27442db933` |
| `raw/exoplanet_archive/toi.csv` | NASA Exoplanet Archive TAP | 2026-12-09 10:49 UTC | 5.1 MB | 1 | 8175 | future: TESS replications | `3e0333dde03d` |
| `raw/gaia/gaia_dr3_kepler_koi_hosts_xmatch.csv` | ESA Gaia archive TAP (gaiadr3.gaia_source + astrophysical_parameters), cone searches at KOI host ra/dec | 2026-12-09 11:14 UTC | 2.0 MB | 1 | 8834 | future: Kepler host distances, radii, RUWE; radius valley with Gaia radii | `7c2125beeb78` |
| `raw/gaia/gaia_dr3_radii.csv` | ESA Gaia archive TAP | 2026-12-09 07:25 UTC | 0.2 MB | 1 | 3642 | A4b (radius valley, Gaia radii) | `b1aeaa85adb3` |
| `raw/mast/kepler_ffi_cutouts` | MAST archive.stsci.edu/missions/kepler/ffi (HTTP range requests) | 2026-12-09 07:40 UTC | 37.6 MB | 54 |  | A5 (Boyajian FFI photometry) | `d3961ac6d13e` |
| `raw/mast/kepler_lc/mastDownload` | MAST via lightkurve | 2026-12-09 07:05 UTC | 19.8 MB | 46 |  | A3, A3b, A6 (Kepler-1708, Kepler-1625), A5 (KIC 8462852 PDCSAP check) | `124ee8c6635e` |
| `results/figures` | this work | 2026-12-09 07:04 UTC | 1.0 MB | 8 |  | A1 to A6 | `155e9c01b5ee` |
| `results/json` | this work | 2026-12-09 07:04 UTC | 0.0 MB | 12 |  | A1 to A6 | `e632a4f0c564` |
| `results/pandora` | this work | 2026-12-09 07:26 UTC | 0.2 MB | 9 |  | A6 (Kepler-1708 Pandora fits) | `ee305237a869` |
| `scratch/probe` | NASA Exoplanet Archive TAP | 2026-12-09 07:01 UTC | 0.0 MB | 1 |  | none | `fa8d30b0ce17` |

Full source URLs / queries and notes per dataset are in `MANIFEST.csv` (`query_or_url`, `note`).

(This copy in the public repo holds only the manifest, this README and `scripts/fetch_all.py`. The data lives outside
the repo in `/workspace/astro-data/` on the box; run `python scripts/fetch_all.py` to rebuild it from the public sources.
Paths in the manifest are relative to that store root.)

## Supabase copy (planned, not uploaded yet)
Target: project `kulrajbuilds` (free plan), private Storage bucket `astro-data` (created Dec 9, 2026, empty).
`scripts/upload_supabase.py --plan` builds a compressed upload list in `.upload_stage/` outside git: 152 objects,
203 MB, largest object 37 MB (under the 50 MB per-file limit, so no splitting). The frozen `snapshots_2026-12-09_paper_runs/`
copies are left out because they are byte-identical to the current DR24 TCE and cumulative KOI tables. Uploading needs
`SUPABASE_URL` and a service-role / secret key in the environment; the Supabase connector has no Storage upload tool.
