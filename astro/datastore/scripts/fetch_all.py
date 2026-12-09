#!/usr/bin/env python3
"""Pulls and catalogues the public astro data used by the rejected-papers-revival astro section.

Free sources only, no accounts, CPU only:
  * NASA Exoplanet Archive TAP (https://exoplanetarchive.ipac.caltech.edu/TAP)
  * ESA Gaia archive TAP (https://gea.esac.esa.int/tap-server/tap), positional crossmatch of Kepler hosts
Already-downloaded Kepler light curves / full-frame-image cutouts (fetched by astro/fetch_lightcurves.py and
astro/fetch_ffi_boyajian.py) and the experiment outputs are registered in the manifest, not re-pulled.

Idempotent: a file that exists is not downloaded again unless --refresh is given. The manifest is rebuilt on every
run; a dataset whose checksum did not change keeps its original date_pulled. Downloads go to a temp file and are
moved into place only on success, so an interrupted run never leaves a half-written table.

usage: python fetch_all.py [--refresh] [--only NAME[,NAME]] [--no-fetch] [--root DIR]
  --refresh   re-pull every remote table
  --no-fetch  only rebuild MANIFEST.csv / README table from what is on disk
Root defaults to $ASTRO_DATA or /workspace/astro-data.  Layout: raw/<source>/, derived/, results/, scripts/.
"""
import argparse, csv, hashlib, io, os, sys, time, datetime as dt
import requests

ROOT = os.environ.get('ASTRO_DATA', '/workspace/astro-data')
EA = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'
CHUNK = 100                            # cone searches per Gaia query
MAX_NEW_BYTES = 5 * 1024 ** 3          # hard stop for new downloads in one run

# name, table, used_by, note
EA_TABLES = [
  ('pscomppars', 'pscomppars', 'A4 (radius valley), A2 context', 'composite planet parameters, one row per confirmed planet'),
  ('ps', 'ps', 'future: radius valley, mass-radius, period ratios', 'planetary systems, every published parameter set'),
  ('cumulative_koi', 'cumulative', 'A2 (peas in a pod), A3, A1c', 'Kepler cumulative KOI table'),
  ('q1_q17_dr25_koi', 'q1_q17_dr25_koi', 'future: DR25 vetting, A1 follow-up', 'Kepler DR25 KOI delivery'),
  ('q1_q17_dr25_sup_koi', 'q1_q17_dr25_sup_koi', 'future: DR25 vetting, A1 follow-up', 'DR25 supplemental KOI (uniform pipeline)'),
  ('q1_q17_dr24_tce', 'q1_q17_dr24_tce', 'A1 (autovetter)', 'DR24 TCEs with autovetter labels'),
  ('q1_q17_dr25_tce', 'q1_q17_dr25_tce', 'future: A1 on DR25', 'DR25 TCEs'),
  ('q1_q17_dr25_ks', 'q1_q17_dr25_ks', 'future: Kepler stellar properties', 'Kepler stellar properties, DR25 (Mathur et al. 2017)'),
  ('q1_q17_dr25_sup_ks', 'q1_q17_dr25_sup_ks', 'future: Kepler stellar properties, Gaia-based radii', 'DR25 supplemental stellar properties'),
  ('toi', 'toi', 'future: TESS replications', 'TESS Project Candidates (TOI)'),
  ('k2pandc', 'k2pandc', 'future: K2 radius valley / occurrence', 'K2 planets and candidates'),
  ('stellarhosts', 'stellarhosts', 'future: host properties', 'stellar hosts'),
  ('keplernames', 'keplernames', 'name lookup', 'Kepler name / KOI / KIC cross-reference'),
  ('k2names', 'k2names', 'name lookup', 'K2 name cross-reference'),
]

# Existing local datasets: (relative path, source, query/URL, used_by, note)
LOCAL = [
  ('raw/exoplanet_archive/snapshots_2026-12-09_paper_runs', 'NASA Exoplanet Archive TAP',
   'select * from q1_q17_dr24_tce / cumulative (same pattern as astro/fetch_data.sh), pulled Dec 9 2026 07:01 UTC',
   'A1, A1b, A1c, A2, A2b (frozen copies the published numbers came from)', 'do not overwrite: results in the README match these files'),
  ('raw/mast/kepler_lc/mastDownload', 'MAST via lightkurve',
   'lk.search_lightcurve("KIC 7906827"/"KIC 4760478"/"KIC 8462852", mission="Kepler", author="Kepler", cadence="long")',
   'A3, A3b, A6 (Kepler-1708, Kepler-1625), A5 (KIC 8462852 PDCSAP check)', 'Kepler long-cadence light curve FITS, all quarters'),
  ('raw/mast/kepler_ffi_cutouts', 'MAST archive.stsci.edu/missions/kepler/ffi (HTTP range requests)',
   'astro/fetch_ffi_boyajian.py: 181-row band around KIC 8462852 from 53 kplr*_ffi-cal.fits files', 'A5 (Boyajian FFI photometry)',
   'cutouts only (~0.7 MB each); full FFIs are 408 MB each and are not stored'),
  ('raw/gaia/gaia_dr3_radii.csv', 'ESA Gaia archive TAP',
   'select source_id, radius_flame*, radius_gspphot, teff_gspphot from gaiadr3.astrophysical_parameters where source_id in (planet-host ids)',
   'A4b (radius valley, Gaia radii)', 'ids come from pscomppars gaia_dr3_id'),
  ('derived/pscomppars_transit.csv', 'NASA Exoplanet Archive TAP', 'select pl_name,... from pscomppars where tran_flag=1 (Dec 9 2026 07:24 UTC, box clock)',
   'A4, A4b', 'subset of raw pscomppars with the columns A4 uses; frozen copy matching the published numbers'),
  ('derived/kepler_lc_npy', 'derived from raw/mast/kepler_lc', 'astro/fetch_lightcurves.py: stitch, quality==0, PDCSAP, saved as [time, flux, flux_err]',
   'A3, A3b, A6', 'KIC 7906827 (Kepler-1708), KIC 4760478 (Kepler-1625)'),
  ('results/json', 'this work', 'astro/*_results.json', 'A1 to A6', 'also tracked in the public repo (hardlinked)'),
  ('results/figures', 'this work', 'astro/figures/*.png', 'A1 to A6', 'also tracked in the public repo (hardlinked)'),
  ('results/pandora', 'this work', 'astro/moonfit_*.npz, moonfit_*_log, moonfit_1708_*.json', 'A6 (Kepler-1708 Pandora fits)',
   'best-fit model curves, sampler logs, per-variant results'),
  ('scratch/probe', 'NASA Exoplanet Archive TAP', 'early column probe', 'none', 'tiny scratch, kept rather than deleted'),
]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def tree_stats(p):
    """(files, bytes, rows, checksum). Directory checksum = sha256 of 'relpath:filesha' lines, sorted."""
    if os.path.isfile(p):
        return 1, os.path.getsize(p), count_rows(p), sha256_file(p)
    entries, size, rows = [], 0, 0
    for d, _, fs in os.walk(p):
        for f in sorted(fs):
            fp = os.path.join(d, f)
            if os.path.islink(fp) and not os.path.exists(fp): continue
            entries.append(f'{os.path.relpath(fp, p)}:{sha256_file(fp)}'); size += os.path.getsize(fp)
    h = hashlib.sha256('\n'.join(sorted(entries)).encode()).hexdigest()
    return len(entries), size, '', h

def count_rows(p):
    if not p.endswith('.csv'): return ''
    with open(p, newline='', encoding='utf-8', errors='replace') as f:
        return max(0, sum(1 for _ in csv.reader(f)) - 1)

def download(url, dest, params=None, data=None, files=None, tries=4):
    os.makedirs(os.path.dirname(dest), exist_ok=True); tmp = dest + '.part'
    for k in range(tries):
        try:
            with requests.post(url, data=data, files=files, timeout=600, stream=True) if (data or files) else \
                 requests.get(url, params=params, timeout=600, stream=True) as r:
                r.raise_for_status()
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
            head = open(tmp, 'rb').read(300)
            if head.lstrip().startswith(b'<?xml') or b'QUERY_STATUS' in head or b'<VOTABLE' in head:
                raise RuntimeError('TAP error: ' + head.decode(errors='replace'))
            os.replace(tmp, dest); return os.path.getsize(dest)
        except Exception as e:
            print(f'  attempt {k + 1} failed: {str(e)[:160]}', flush=True); time.sleep(5 * (k + 1))
    if os.path.exists(tmp): os.remove(tmp)
    return None

def fetch_ea(root, refresh, only, budget):
    out = []
    for name, table, used, note in EA_TABLES:
        dest = os.path.join(root, 'raw/exoplanet_archive', f'{name}.csv')
        src = f'{EA}?query=select+*+from+{table}&format=csv'
        out.append((os.path.relpath(dest, root), 'NASA Exoplanet Archive TAP', src, used, note))
        if only and name not in only: continue
        if os.path.exists(dest) and not refresh: print(f'skip  {name} (exists)'); continue
        if budget[0] <= 0: print(f'SKIP  {name}: new-data budget used up'); continue
        t0 = time.time(); n = download(src, dest)
        if n is None: print(f'FAIL  {name}'); continue
        budget[0] -= n; print(f'pulled {name}: {n / 1e6:.1f} MB in {time.time() - t0:.0f}s', flush=True)
    return out

def fetch_gaia_kepler_hosts(root, refresh, only, budget):
    """Positional crossmatch of every Kepler KOI host against Gaia DR3 (2 arcsec; KIC positions are epoch 2000 and Gaia
    is epoch 2016, so a few high-proper-motion hosts can miss). Gaia's TAP does not use its spatial index for uploaded
    tables (a 250-row upload timed out), so this sends batches of CHUNK cone searches OR'd together in one ADQL query,
    then matches to kepid locally. One output row per (kepid, Gaia source) pair within 2 arcsec, with sep_arcsec;
    take the smallest sep_arcsec per kepid, ties broken by closeness of Kepler mag to G."""
    import numpy as np, math
    rel = 'raw/gaia/gaia_dr3_kepler_koi_hosts_xmatch.csv'; dest = os.path.join(root, rel)
    row = (rel, 'ESA Gaia archive TAP (gaiadr3.gaia_source + astrophysical_parameters), cone searches at KOI host ra/dec',
           'ADQL: batches of 1=CONTAINS(POINT,CIRCLE(ra,dec,2 arcsec)) for unique KOI hosts in raw/exoplanet_archive/cumulative_koi.csv; matched to kepid locally',
           'future: Kepler host distances, radii, RUWE; radius valley with Gaia radii', 'columns: kepid, sep_arcsec, source_id, parallax, pm, G, BP-RP, RUWE, GSP-Phot and FLAME parameters')
    if (only and 'gaia_kepler_hosts' not in only) or (os.path.exists(dest) and not refresh): return [row]
    src = os.path.join(root, 'raw/exoplanet_archive/cumulative_koi.csv')
    if not os.path.exists(src): print('SKIP gaia xmatch: cumulative_koi.csv missing'); return [row]
    hosts, seen = [], set()
    with open(src, newline='') as f:
        for r in csv.DictReader(f):
            if r['kepid'] in seen or not r['ra'] or not r['dec']: continue
            seen.add(r['kepid']); hosts.append((int(r['kepid']), float(r['ra']), float(r['dec'])))
    cols = 'g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmdec, g.phot_g_mean_mag, g.bp_rp, g.ruwe'
    apcols = 'source_id, teff_gspphot, logg_gspphot, radius_gspphot, distance_gspphot, radius_flame, radius_flame_lower, radius_flame_upper, mass_flame'
    print(f'gaia crossmatch of {len(hosts)} KOI hosts, {CHUNK} cones per query ...', flush=True)
    t0 = time.time(); tmpd = dest + '.chunks'; os.makedirs(tmpd, exist_ok=True); parts = []
    for i in range(0, len(hosts), CHUNK):
        cp = os.path.join(tmpd, f'{i:06d}.csv'); parts.append(cp)
        if os.path.exists(cp): continue
        cones = ' OR '.join(f"1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{ra:.7f},{dec:.7f},{2.0 / 3600:.8f}))" for _, ra, dec in hosts[i:i + CHUNK])
        q = f"SELECT {cols} FROM gaiadr3.gaia_source AS g WHERE {cones}"   # no join: a join makes Gaia's server drop the spatial index (60 s vs 3 s)
        n = download(GAIA, cp, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q))
        if n is None: print(f'FAIL  gaia chunk {i} (finished chunks are kept; rerun to resume)'); return [row]
        if (i // CHUNK) % 10 == 0: print(f'  {i + CHUNK}/{len(hosts)} hosts queried, {time.time() - t0:.0f}s', flush=True)
    g_rows, header = [], None
    for cp in parts:
        rd = list(csv.reader(open(cp)))
        header = rd[0]; g_rows += rd[1:]
    # astrophysical parameters (GSP-Phot, FLAME) by source_id, a separate cheap query
    ids = sorted({r[0] for r in g_rows}); apd = {}; aph = None
    for i in range(0, len(ids), 400):
        cp = os.path.join(tmpd, f'ap_{i:06d}.csv')
        if not os.path.exists(cp):
            q = f"SELECT {apcols} FROM gaiadr3.astrophysical_parameters WHERE source_id IN ({','.join(ids[i:i + 400])})"
            if download(GAIA, cp, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q)) is None:
                print(f'FAIL  gaia astrophysical_parameters chunk {i} (rerun to resume)'); return [row]
        parts.append(cp); rd = list(csv.reader(open(cp))); aph = rd[0]
        for r in rd[1:]: apd[r[0]] = r[1:]
    header = header + aph[1:]; blank = [''] * (len(aph) - 1)
    g_rows = [r + apd.get(r[0], blank) for r in g_rows]
    hv = np.array([[math.cos(math.radians(d)) * math.cos(math.radians(r)), math.cos(math.radians(d)) * math.sin(math.radians(r)), math.sin(math.radians(d))] for _, r, d in hosts])
    ira, idec = header.index('ra'), header.index('dec')
    tmp = dest + '.part'
    with open(tmp, 'w', newline='') as out:
        w = csv.writer(out); w.writerow(['kepid', 'sep_arcsec'] + header)
        gv = np.array([[math.cos(math.radians(float(r[idec]))) * math.cos(math.radians(float(r[ira]))), math.cos(math.radians(float(r[idec]))) * math.sin(math.radians(float(r[ira]))), math.sin(math.radians(float(r[idec])))] for r in g_rows])
        for gi, r in enumerate(g_rows):
            ang = np.degrees(np.arccos(np.clip(hv @ gv[gi], -1, 1))) * 3600
            for hi in np.where(ang < 2.0)[0]: w.writerow([hosts[hi][0], f'{ang[hi]:.4f}'] + r)
    os.replace(tmp, dest)
    for cp in parts: os.remove(cp)
    os.rmdir(tmpd); n = os.path.getsize(dest)
    budget[0] -= n; print(f'pulled gaia xmatch: {n / 1e6:.1f} MB in {time.time() - t0:.0f}s', flush=True); return [row]

def build_manifest(root, entries, old):
    rows = []
    for rel, source, query, used, note in entries:
        p = os.path.join(root, rel)
        if not os.path.exists(p): continue
        nfiles, size, nrows, sha = tree_stats(p)
        prev = old.get(rel)
        if prev and prev['sha256'] == sha: date = prev['date_pulled']
        else:
            mt = [os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs] if os.path.isdir(p) else [os.path.getmtime(p)]
            date = dt.datetime.fromtimestamp(min(mt or [os.path.getmtime(p)]), dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        rows.append(dict(path=rel, source=source, query_or_url=query, date_pulled=date, bytes=size, files=nfiles,
                         rows=nrows, used_by=used, sha256=sha, note=note))
    return rows

README_HEAD = '''# astro-data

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

'''

def write_readme(root, rows):
    def mb(b): return f'{int(b) / 1e6:.1f} MB'
    lines = ['| path | source | date pulled | size | files | rows | used by | sha256 (first 12) |', '|---|---|---|---|---|---|---|---|']
    for r in sorted(rows, key=lambda r: r['path']):
        lines.append(f"| `{r['path']}` | {r['source']} | {r['date_pulled']} | {mb(r['bytes'])} | {r['files']} | {r['rows']} | {r['used_by']} | `{r['sha256'][:12]}` |")
    lines += ['', 'Full source URLs / queries and notes per dataset are in `MANIFEST.csv` (`query_or_url`, `note`).', '']
    open(os.path.join(root, 'README.md'), 'w').write(README_HEAD + '\n'.join(lines))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--refresh', action='store_true'); ap.add_argument('--no-fetch', action='store_true')
    ap.add_argument('--only', default=''); ap.add_argument('--root', default=ROOT); a = ap.parse_args()
    root = a.root; only = set(filter(None, a.only.split(','))); budget = [MAX_NEW_BYTES]
    for d in ('raw/exoplanet_archive', 'raw/mast', 'raw/gaia', 'derived', 'results', 'scratch'): os.makedirs(os.path.join(root, d), exist_ok=True)
    entries = [(r, s, q, u, n) for r, s, q, u, n in LOCAL]
    if a.no_fetch:
        entries += [(f'raw/exoplanet_archive/{n}.csv', 'NASA Exoplanet Archive TAP', f'{EA}?query=select+*+from+{t}&format=csv', u, nt) for n, t, u, nt in EA_TABLES]
        entries += fetch_gaia_kepler_hosts(root, False, {'none'}, budget)
    else:
        entries += fetch_ea(root, a.refresh, only, budget)
        entries += fetch_gaia_kepler_hosts(root, a.refresh, only, budget)
    mpath = os.path.join(root, 'MANIFEST.csv'); old = {}
    if os.path.exists(mpath):
        with open(mpath, newline='') as f: old = {r['path']: r for r in csv.DictReader(f)}
    rows = build_manifest(root, entries, old)
    fields = ['path', 'source', 'query_or_url', 'date_pulled', 'bytes', 'files', 'rows', 'used_by', 'sha256', 'note']
    with open(mpath, 'w', newline='') as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r['path']))
    write_readme(root, rows)
    tot = sum(int(r['bytes']) for r in rows)
    print(f'manifest: {len(rows)} datasets, {tot / 1e6:.1f} MB -> {mpath}')

if __name__ == '__main__': main()
