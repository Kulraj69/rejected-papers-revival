# Replication: "KIC 8462852 Faded Throughout the Kepler Mission" (Montet & Simon 2016, ApJL 830, L39)
# Claims tested, from the Kepler full-frame images (FFIs):
#   (1) over the first ~1000 days the star faded linearly at 0.341 +- 0.041 % per year (~0.9% total);
#   (2) then it dropped by ~2.5% in ~200 days (from BKJD ~1100), ~3% total over the mission;
#   (3) none of 193 nearby comparison stars shows a >2% drop or 3% cumulative fading, and only one
#       fades as fast as 0.341 %/yr.
# Disputes in print: Schaefer 2016 (DASCH plates, 0.165 mag/century = 0.152 %/yr) vs Hippke et al.
# 2016, 2017 and Lund et al. 2016 (the plate dimming is a calibration step). That dispute is about
# 1890-1989 plates, which are not NASA Kepler data; here we can only test the Kepler-era rate against
# the DASCH rate, and whether the Kepler fading could itself be a detector systematic.
# Data: 53 calibrated Kepler FFIs from MAST (fetch_ffi_boyajian.py reads only a 181-row band around
# the star from each). Method: box aperture photometry with local background for the target and every
# isolated star of similar brightness in the band; an ensemble of comparison stars removes common-mode
# changes per image; then flux = season offset (4 roll orientations) + a piecewise linear trend.
# The same pipeline is run with each comparison star as the "target". CPU only, numpy, fixed seed.
import numpy as np, glob, json, time
from scipy.ndimage import maximum_filter, uniform_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t_start = time.time(); rng = np.random.default_rng(0)
R_AP, BG_IN, BG_OUT = 4, 7, 10           # 9x9 aperture, background box annulus 15..21 px
files = sorted(glob.glob('data/ffi/*.npz')); Z = [dict(np.load(f)) for f in files]
for z, f in zip(Z, files): z['name'] = f.split('/')[-1][:-4]
T = np.array([float(z['t']) for z in Z]); SEAS = np.array([int(z['season']) for z in Z])

def phot(img, x, y, r=R_AP):
    xi, yi = int(round(x)), int(round(y))
    if yi - BG_OUT < 0 or yi + BG_OUT >= img.shape[0] or xi - BG_OUT < 0 or xi + BG_OUT >= img.shape[1]: return np.nan
    box = img[yi - BG_OUT:yi + BG_OUT + 1, xi - BG_OUT:xi + BG_OUT + 1]
    yy, xx = np.mgrid[-BG_OUT:BG_OUT + 1, -BG_OUT:BG_OUT + 1]; ring = np.maximum(abs(yy), abs(xx)) >= BG_IN
    bg = np.median(box[ring]); ap = box[BG_OUT - r:BG_OUT + r + 1, BG_OUT - r:BG_OUT + r + 1]
    return float(ap.sum() - bg * ap.size)

def recentre(img, x, y, s=3):
    xi, yi = int(round(x)), int(round(y)); sub = img[yi - s:yi + s + 1, xi - s:xi + s + 1]
    if sub.shape != (2 * s + 1, 2 * s + 1): return x, y
    j, i = np.unravel_index(np.argmax(sub), sub.shape); return xi - s + i, yi - s + j

# Target position per image: brightest pixel within +-8 px of the WCS position (the FFI WCS is off by a few px)
for z in Z:
    x0, y0 = float(z['x']), float(z['y']) - int(z['row0'])
    z['tx'], z['ty'] = recentre(z['img'], x0, y0, s=8)
# Comparison stars, per season: local maxima in the season's median image, similar brightness, isolated
stars = {}
for s in np.unique(SEAS):
    idx = np.where(SEAS == s)[0]
    ref = np.median(np.stack([Z[i]['img'] for i in idx]), 0)
    tx, ty = np.median([Z[i]['tx'] for i in idx]), np.median([Z[i]['ty'] for i in idx])
    ft = phot(ref, tx, ty)
    sm = uniform_filter(ref, 3); pk = (sm == maximum_filter(sm, 15)) & (sm > np.median(ref) * 5)
    ys, xs = np.where(pk); keep = []
    for x, y in zip(xs, ys):
        if x < 25 or x > 1095 or y < BG_OUT + 2 or y > ref.shape[0] - BG_OUT - 3: continue
        if abs(x - tx) < 12 and abs(y - ty) < 12: continue
        f = phot(ref, x, y)
        if not (0.25 * ft < f < 2.5 * ft): continue
        # isolation: nothing brighter than 10% of the star's peak 5-10 px away
        box = sm[y - 10:y + 11, x - 10:x + 11].copy(); box[5:16, 5:16] = 0
        if box.max() > 0.1 * sm[y, x]: continue
        if ref[y - 1:y + 2, x - 1:x + 2].max() > 0.95 * ref.max(): continue
        keep.append((x - tx, y - ty))      # offsets from the target, so pointing shifts carry over
    stars[int(s)] = keep
    print('season', s, 'images', len(idx), 'comparison stars', len(keep), flush=True)

# Raw photometry: target and comparisons in every image
F = []; for_targ = []
for z, s in zip(Z, SEAS):
    img = z['img']; row = [phot(img, z['tx'], z['ty'])]
    for dx, dy in stars[int(s)]:
        x, y = recentre(img, z['tx'] + dx, z['ty'] + dy, s=2); row.append(phot(img, x, y))
    F.append(np.array(row))

# Q0 commissioning FFIs (8 images within 1.1 days) are averaged into one epoch, so they do not dominate
q0 = T < 120
def epochs(vals):
    v = np.array(vals, float); return np.concatenate([[np.nanmedian(v[q0])], v[~q0]])
TE = epochs(T); SE = np.concatenate([[SEAS[q0][0]], SEAS[~q0]])

def rel_lightcurve(j_target, s_filter=None):
    """relative flux of star j (0 = KIC 8462852) per image: divided by the ensemble of the other stars
    of the same season (each normalised by its own season median). Returns log10 flux per epoch."""
    out = np.full(len(Z), np.nan)
    for s in np.unique(SEAS):
        idx = np.where(SEAS == s)[0]; M = np.stack([F[i] for i in idx])     # images x stars
        norm = M / np.nanmedian(M, 0)
        comp = [k for k in range(1, M.shape[1]) if k != j_target]
        ens = np.nanmedian(norm[:, comp], 1)
        out[idx] = M[:, j_target] / np.nanmedian(M[:, j_target]) / ens
    return epochs(out)

def design(t, seas, knots):
    cols = [(seas == s).astype(float) for s in range(4)]
    base = np.minimum(t, knots[0]) - t.min() if knots else t - t.min()
    cols.append(base)
    if knots:
        cols.append(np.clip(t - knots[0], 0, knots[1] - knots[0])); cols.append(np.clip(t - knots[1], 0, None))
    return np.column_stack(cols)

def fit(y, t, seas, knots=None, mask=None):
    m = np.isfinite(y) if mask is None else (np.isfinite(y) & mask)
    X = design(t[m], seas[m], knots); keepc = X.any(0); X = X[:, keepc]
    beta, *_ = np.linalg.lstsq(X, y[m], rcond=None); r = y[m] - X @ beta
    dof = max(1, m.sum() - X.shape[1]); s2 = r @ r / dof; cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), float(np.sqrt(s2)), X, m, keepc

PCT_PER_YR = 365.25 * 100
yT = rel_lightcurve(0); lyT = np.log(yT)            # natural log: slope x 100 = % per unit time
early = TE < 1100
b, e, rms, *_ = fit(lyT, TE, SE, mask=early)
slope_early, slope_early_err = -b[-1] * PCT_PER_YR, e[-1] * PCT_PER_YR
# Piecewise model with knots on a grid (MS16: change of slope near 1100, flattening near 1300)
best = None
for k1 in np.arange(950, 1251, 10):
    for k2 in np.arange(k1 + 60, 1451, 10):
        bb, ee, rr, X, m, kc = fit(lyT, TE, SE, knots=[k1, k2])
        if best is None or rr < best[2]: best = (bb, ee, rr, (k1, k2))
bb, ee, rr, (k1, k2) = best
s1, s2, s3 = -bb[-3] * PCT_PER_YR, -bb[-2] * PCT_PER_YR, -bb[-1] * PCT_PER_YR
drop_fast = (1 - np.exp(bb[-2] * (k2 - k1))) * 100
g_end = bb[-3] * (k1 - TE.min()) + bb[-2] * (k2 - k1) + bb[-1] * (TE.max() - k2)
total = (1 - np.exp(g_end)) * 100
print(f'KIC 8462852: early slope {slope_early:.3f} +- {slope_early_err:.3f} %/yr (MS16 0.341 +- 0.041); rms {rms*100:.3f}%')
print(f'piecewise knots {k1},{k2}: slopes {s1:.2f}, {s2:.2f}, {s3:.2f} %/yr; fast drop {drop_fast:.2f}%; total {total:.2f}%')

# Comparison stars: same pipeline, each as the target (season-specific stars: a star exists in one season only,
# so a per-star long-term fit uses its ~13 epochs with one offset)
comp_slopes, comp_drops, comp_dsig = [], [], []
def drop_sigma(pre, post):
    sd = np.std(pre, ddof=1) if len(pre) > 2 else np.nan
    return (np.median(pre) - np.median(post)) / (sd * np.sqrt(1 / len(pre) + 1 / len(post)))
for s in range(4):
    for j in range(1, len(stars[s]) + 1):
        y = np.full(len(Z), np.nan); idx = np.where(SEAS == s)[0]; M = np.stack([F[i] for i in idx])
        norm = M / np.nanmedian(M, 0); comp = [k for k in range(1, M.shape[1]) if k != j]
        y[idx] = M[:, j] / np.nanmedian(M[:, j]) / np.nanmedian(norm[:, comp], 1)
        ly = np.log(epochs(y)); mm = np.isfinite(ly) & (SE == s)
        if mm.sum() < 8: continue
        tt = TE[mm]; A = np.column_stack([np.ones(mm.sum()), tt - tt.min()])
        be = np.linalg.lstsq(A[tt < 1100], ly[mm][tt < 1100], rcond=None)[0]; comp_slopes.append(-be[1] * PCT_PER_YR)
        pre, post = ly[mm][tt < 1000], ly[mm][tt > 1250]
        if len(pre) and len(post):
            comp_drops.append((1 - np.exp(np.median(post) - np.median(pre))) * 100); comp_dsig.append(drop_sigma(pre, post))
# the target's own single-season version of the same statistics, for a like-for-like comparison
targ_season = []
for s in range(4):
    mm = np.isfinite(lyT) & (SE == s); tt = TE[mm]
    A = np.column_stack([np.ones(mm.sum()), tt - tt.min()]); be = np.linalg.lstsq(A[tt < 1100], lyT[mm][tt < 1100], rcond=None)[0]
    pre, post = lyT[mm][tt < 1000], lyT[mm][tt > 1250]
    targ_season.append(dict(season=s, slope_pct_yr=float(-be[1] * PCT_PER_YR), drop_pct=float((1 - np.exp(np.median(post) - np.median(pre))) * 100),
                            drop_sigma=float(drop_sigma(pre, post))))
comp_slopes, comp_drops, comp_dsig = np.array(comp_slopes), np.array(comp_drops), np.array(comp_dsig)
n_fast = int(np.sum(comp_slopes >= slope_early)); n_drop2 = int(np.sum(comp_drops >= 2.0))
tmin_drop = min(d['drop_pct'] for d in targ_season)
print(f'comparison stars {len(comp_slopes)}: slope median {np.median(comp_slopes):.3f}, sd {np.std(comp_slopes):.3f} %/yr; '
      f'>= target slope: {n_fast}; drop >= 2%: {n_drop2}; target per-season drops {[round(d["drop_pct"],2) for d in targ_season]}')

# Extension: aperture-size robustness (7x7 and 11x11 boxes) for the early slope and the total change
ext = {}
for r_ap in (3, 5):
    Fsave = F; F = []
    for z, s in zip(Z, SEAS):
        img = z['img']; row = [phot(img, z['tx'], z['ty'], r=r_ap)]
        for dx, dy in stars[int(s)]:
            x, y = recentre(img, z['tx'] + dx, z['ty'] + dy, s=2); row.append(phot(img, x, y, r=r_ap))
        F.append(np.array(row))
    ly = np.log(rel_lightcurve(0)); b2, e2, *_ = fit(ly, TE, SE, mask=early)
    b3, e3, r3, *_ = fit(ly, TE, SE, knots=[k1, k2])
    g3 = b3[-3] * (k1 - TE.min()) + b3[-2] * (k2 - k1) + b3[-1] * (TE.max() - k2)
    ext[f'aperture_{2*r_ap+1}px'] = dict(early_slope=float(-b2[-1] * PCT_PER_YR), early_slope_err=float(e2[-1] * PCT_PER_YR),
                                          total_change_pct=float((1 - np.exp(g3)) * 100))
    F = Fsave
print('aperture check', ext)
# Extension: the dips. Flag FFIs that fall inside a known dip using the long-cadence PDCSAP light curve
import lightkurve as lk
lcs = lk.search_lightcurve('KIC 8462852', mission='Kepler', cadence='long', author='Kepler').download_all(download_dir='data/mast')
lc = lcs.stitch().remove_nans(); lt = np.asarray(lc.time.value, float)
lf = np.asarray(lc.flux.value.filled(np.nan) if hasattr(lc.flux.value, 'filled') else lc.flux.value, float)
in_dip = np.array([np.nanmin(lf[np.abs(lt - t) < 0.5]) < 0.995 if np.any(np.abs(lt - t) < 0.5) else False for t in TE])
bd, ed, *_ = fit(lyT, TE, SE, mask=early & ~in_dip)
ext['excluding_ffis_in_dips'] = dict(n_flagged=int(in_dip.sum()), flagged_t=TE[in_dip].round(1).tolist(),
                                    early_slope=float(-bd[-1] * PCT_PER_YR), early_slope_err=float(ed[-1] * PCT_PER_YR))
print('dip check', ext['excluding_ffis_in_dips'])

res = dict(paper=dict(early_slope_pct_yr=0.341, early_slope_err=0.041, fast_drop_pct='~2.5 over ~200 d from ~1100',
                      total_pct='~3', dasch_rate_pct_yr=0.152, n_comparison=193),
           n_ffi=len(Z), n_epochs=int(len(TE)), n_comparison_stars={int(k): len(v) for k, v in stars.items()},
           early_slope_pct_yr=float(slope_early), early_slope_err=float(slope_early_err), early_rms_pct=rms * 100,
           early_vs_dasch_sigma=float((slope_early - 0.152) / np.hypot(slope_early_err, 0.012)),
           piecewise=dict(knots=[float(k1), float(k2)], slopes_pct_yr=[float(s1), float(s2), float(s3)],
                          fast_drop_pct=float(drop_fast), total_change_pct=float(total), rms_pct=rr * 100),
           target_per_season=targ_season,
           comparison=dict(n=int(len(comp_slopes)), slope_median=float(np.median(comp_slopes)), slope_sd=float(np.std(comp_slopes)),
                           n_slope_ge_target=n_fast, n_drop=int(len(comp_drops)), drop_median=float(np.median(comp_drops)),
                           drop_sd=float(np.std(comp_drops)), n_drop_ge_2pct=n_drop2, max_drop=float(comp_drops.max()),
                           drops_ge_2pct_sigma=[float(x) for x in comp_dsig[comp_drops >= 2]],
                           n_drop_sigma_ge_target_min=int(np.sum(comp_dsig >= min(d['drop_sigma'] for d in targ_season))),
                           max_drop_sigma=float(np.nanmax(comp_dsig))),
           extensions=ext)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
off = {s: bb[s] for s in range(4)}
yc = np.array([lyT[i] - off[SE[i]] for i in range(len(TE))])
for s, mk in zip(range(4), 'osD^'):
    m = SE == s; ax[0].plot(TE[m], (np.exp(yc[m]) - 1) * 100, mk, label=f'season {s}')
tt = np.linspace(TE.min(), TE.max(), 400); g = design(tt, np.zeros(len(tt), int), [k1, k2])[:, 4:] @ bb[-3:]
ax[0].plot(tt, (np.exp(g) - 1) * 100, 'k-', label='piecewise fit'); ax[0].set_xlabel('BKJD (BJD - 2454833)'); ax[0].set_ylabel('relative flux (%)')
ax[0].set_title(f'KIC 8462852 from {len(Z)} Kepler FFIs (season offsets removed)'); ax[0].legend(fontsize=7)
ax[1].hist(comp_slopes, 30, alpha=.7, label=f'{len(comp_slopes)} comparison stars')
ax[1].axvline(slope_early, c='r', label=f'KIC 8462852 {slope_early:.2f} %/yr'); ax[1].axvline(0.341, c='k', ls=':', label='MS16 0.341')
ax[1].set_xlabel('fading rate before BKJD 1100 (% per year)'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('figures/boyajian.png', dpi=120)
res['runtime_s'] = round(time.time() - t_start, 1); json.dump(res, open('boyajian_results.json', 'w'), indent=1)
print('done', res['runtime_s'])
