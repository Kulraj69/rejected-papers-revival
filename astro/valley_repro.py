# Replication: "Evolution of the Radius Valley around Low-mass Stars from Kepler and K2"
# (Cloutier & Menou 2020, AJ 159, 211).
# Claim tested: around low-mass stars (Teff < 4700 K) the radius valley rises with orbital period,
#   d log R_valley / d log P = +0.058 +- 0.022  (and vs insolation: -0.060 +- 0.025),
# the opposite sign to Sun-like stars (-0.11 +- 0.03 in P, +0.12 +- 0.02 in F; Martinez et al. 2019),
# which they read as support for gas-poor formation. Valley centre 1.54 +- 0.16 R_earth.
# Data: NASA Exoplanet Archive pscomppars (confirmed transiting planets, Kepler + K2 + TESS, Dec 2026),
#   Gaia DR3 FLAME radii as a check. CM2020 used completeness-corrected occurrence rates; here there is
#   no completeness correction, so this tests whether the sign shows up in the raw confirmed-planet
#   sample, not their exact number.
# Methods (each run on the FGK control sample first, where the answer is known to be negative):
#   gap:  the line log R = m log X + c that leaves the emptiest band (Gaussian-weighted count, width
#         0.04 dex) among the planets, grid search, bootstrap over planets with radii redrawn from errors.
#   gmm:  in period (or insolation) quantile bins, a 2-component Gaussian mixture on log R; valley =
#         density minimum between the two means; straight line through the bin valleys; bootstrap.
# CPU only, numpy + scikit-learn, fixed seeds.
import numpy as np, pandas as pd, json, time
from sklearn.mixture import GaussianMixture
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t0 = time.time(); NBOOT = 300
d = pd.read_csv('data/pscomppars_transit.csv')
g = pd.read_csv('data/gaia_dr3_radii.csv')
d['sid'] = d.gaia_dr3_id.str.split().str[-1].astype(float)
d = d.merge(g[['source_id', 'radius_flame']], left_on='sid', right_on='source_id', how='left')
d['rerr'] = (d.pl_radeerr1 - d.pl_radeerr2) / 2
base = (d.pl_rade > 0.7) & (d.pl_rade < 4.0) & (d.pl_orbper > 0.5) & (d.pl_orbper < 100) & (d.rerr / d.pl_rade < 0.2)
SAMPLES = {'FGK (4700-6500 K)': base & (d.st_teff >= 4700) & (d.st_teff < 6500),
           'low-mass (<4700 K)': base & (d.st_teff < 4700),
           'K (3900-4700 K)': base & (d.st_teff >= 3900) & (d.st_teff < 4700),
           'M (<3900 K)': base & (d.st_teff < 3900)}

def gap_fit(lx, lr, x_ref, cgrid, mgrid=np.linspace(-0.3, 0.3, 61), w=0.04, flank=0.12):
    # c is parameterised as the valley radius (log) at x_ref, so the search range is physical.
    # Score = Gaussian-weighted count in the band / mean count in two flanking bands +-flank dex away
    # (a contrast, so a line through a sparse edge of the data does not win). Both flanks need >= 15.
    M, C = np.meshgrid(mgrid, cgrid, indexing='ij')
    dist = lr[None, None] - (M[..., None] * (lx[None, None] - x_ref) + C[..., None])
    k = lambda off: np.exp(-0.5 * ((dist - off) / w) ** 2).sum(-1)
    band, lo, hi = k(0.0), k(-flank), k(flank)
    score = np.where((lo >= 15) & (hi >= 15), band / (0.5 * (lo + hi)), np.inf)
    i, j = np.unravel_index(np.argmin(score), score.shape)
    return mgrid[i], cgrid[j]

def gmm_fit(lx, lr, nbins=4, seed=0):
    qs = np.quantile(lx, np.linspace(0, 1, nbins + 1)); xs, vs = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (lx >= lo) & (lx <= hi)
        if m.sum() < 20: continue
        gm = GaussianMixture(2, random_state=seed).fit(lr[m, None])
        mu = np.sort(gm.means_.ravel()); grid = np.linspace(mu[0], mu[1], 200)
        if mu[1] - mu[0] < 0.05: continue
        dens = np.exp(gm.score_samples(grid[:, None])); xs.append(np.median(lx[m])); vs.append(grid[np.argmin(dens)])
    if len(xs) < 3: return np.nan, np.nan, np.nan
    m, c = np.polyfit(xs, vs, 1); return m, c, float(10 ** np.mean(vs))

def run(mask, xcol, seed):
    rng = np.random.default_rng(seed)
    s = d[mask & d[xcol].notna() & (d[xcol] > 0)]
    lx = np.log10(s[xcol].values); R = s.pl_rade.values; E = s.rerr.values
    x_ref = 1.0 if xcol == 'pl_orbper' else 2.0          # 10 days or 100 S_earth
    cgrid = np.log10(np.linspace(1.3, 2.4, 45))
    m0, c0 = gap_fit(lx, np.log10(R), x_ref, cgrid); g0 = gmm_fit(lx, np.log10(R), seed=seed)
    bm, bc, bg = [], [], []
    for b in range(NBOOT):
        ii = rng.integers(0, len(R), len(R)); Rb = np.clip(R[ii] + E[ii] * rng.standard_normal(len(ii)), 0.3, None)
        m, c = gap_fit(lx[ii], np.log10(Rb), x_ref, cgrid); bm.append(m)
        gb = gmm_fit(lx[ii], np.log10(Rb), seed=b); bg.append(gb[0]); bc.append(gb[2])
    bm, bg = np.array(bm), np.array(bg); bg = bg[np.isfinite(bg)]
    bc = np.array([v for v in bc if np.isfinite(v)])  # gmm valley centres
    return dict(n=int(len(R)), x=xcol,
                gap=dict(slope=float(m0), valley_R_at_ref=float(10 ** c0), boot_mean=float(bm.mean()), boot_sd=float(bm.std()),
                         boot_ci68=[float(np.percentile(bm, 16)), float(np.percentile(bm, 84))], frac_positive=float(np.mean(bm > 0))),
                gmm=dict(slope=float(g0[0]), valley_centre_R=float(g0[2]), centre_boot_sd=float(bc.std()), boot_mean=float(bg.mean()), boot_sd=float(bg.std()), n_ok=int(len(bg)),
                         frac_positive=float(np.mean(bg > 0)))), (lx, R, m0, c0, x_ref)

res = dict(paper=dict(lowmass_slope_P=0.058, lowmass_slope_P_err=0.022, lowmass_slope_F=-0.060, lowmass_slope_F_err=0.025,
                      FGK_slope_P_Martinez2019=-0.11, FGK_slope_F_Martinez2019=0.12, valley_centre=1.54),
           nboot=NBOOT, cuts='0.7<R<4, 0.5<P<100 d, radius error <20%, tran_flag=1')
plotdata = {}
for k, (name, mask) in enumerate(SAMPLES.items()):
    for xcol in ['pl_orbper', 'pl_insol']:
        r, pdict = run(mask, xcol, seed=k); res[f'{name} | {xcol}'] = r; plotdata[(name, xcol)] = pdict
        print(name, xcol, 'n', r['n'], 'gap slope', round(r['gap']['slope'], 3), '+-', round(r['gap']['boot_sd'], 3),
              'P(>0)', round(r['gap']['frac_positive'], 2), '| gmm', round(r['gmm']['slope'], 3), '+-', round(r['gmm']['boot_sd'], 3),
              'gap valley R@ref', round(r['gap']['valley_R_at_ref'], 2), 'gmm centre', round(r['gmm']['valley_centre_R'], 2), flush=True)
# Extension: Gaia DR3 FLAME stellar radii. R_p scaled by R*(Gaia)/R*(archive); FLAME is unreliable for
# cool M dwarfs, so this is run on the low-mass sample where FLAME exists and on FGK.
d_orig = d.copy()
ok = d.radius_flame.notna() & d.st_rad.notna()
d.loc[ok, 'pl_rade'] = d.pl_rade[ok] * d.radius_flame[ok] / d.st_rad[ok]; d.loc[ok, 'rerr'] = d.rerr[ok] * d.radius_flame[ok] / d.st_rad[ok]
res['gaia_radius_ratio_median'] = {n: float(np.nanmedian((d_orig.radius_flame / d_orig.st_rad)[m & ok])) for n, m in SAMPLES.items()}
for k, name in enumerate(['FGK (4700-6500 K)', 'low-mass (<4700 K)']):
    m = (d.pl_rade > 0.7) & (d.pl_rade < 4.0) & (d.pl_orbper > 0.5) & (d.pl_orbper < 100) & (d.rerr / d.pl_rade < 0.2) & ok
    m &= (d.st_teff >= 4700) & (d.st_teff < 6500) if name.startswith('FGK') else (d.st_teff < 4700)
    r, _ = run(m, 'pl_orbper', seed=10 + k); res[f'GAIA {name} | pl_orbper'] = r
    print('GAIA', name, 'n', r['n'], 'gap slope', round(r['gap']['slope'], 3), '+-', round(r['gap']['boot_sd'], 3),
          'P(>0)', round(r['gap']['frac_positive'], 2), '| gmm', round(r['gmm']['slope'], 3), '+-', round(r['gmm']['boot_sd'], 3), flush=True)
d = d_orig
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for a, key in zip(ax.ravel(), [('FGK (4700-6500 K)', 'pl_orbper'), ('low-mass (<4700 K)', 'pl_orbper'),
                               ('FGK (4700-6500 K)', 'pl_insol'), ('low-mass (<4700 K)', 'pl_insol')]):
    lx, R, m0, c0, x_ref = plotdata[key]; r = res[f'{key[0]} | {key[1]}']
    a.semilogy(lx, R, '.', ms=3, alpha=.5); xx = np.linspace(lx.min(), lx.max(), 10)
    a.plot(xx, 10 ** (m0 * (xx - x_ref) + c0), 'r-', label=f"gap line slope {m0:+.2f} (boot sd {r['gap']['boot_sd']:.2f})")
    a.set_xlabel('log10 P [d]' if key[1] == 'pl_orbper' else 'log10 S [S_earth]'); a.set_ylabel('R_p [R_earth]')
    a.set_title(f'{key[0]}, n={len(R)}', fontsize=9); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig('figures/valley.png', dpi=120)
res['runtime_s'] = round(time.time() - t0, 1); json.dump(res, open('valley_results.json', 'w'), indent=1)
print('done', res['runtime_s'])
