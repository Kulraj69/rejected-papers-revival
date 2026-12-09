# Replication (simplified): the Kepler-only evidence for the exomoon candidates
#   Kepler-1708 b-i (Kipping et al. 2022, Nature Astronomy 6, 367): "4.8 sigma", 1% false-positive
#     probability from 200 injections of planet-only transits into the same Kepler light curve.
#   Kepler-1625 b-i (Teachey & Kipping 2018, Science Advances 4, eaav1784; Kepler-only signal in
#     Teachey, Kipping & Schmitt 2018, AJ 155, 36).
# Contested by Heller & Hippke 2024 (Nature Astronomy 8, 193): false-positive rates of 1.6% (1708)
# and 10.9% (1625) from injection-retrieval, and "large exomoons unlikely". Kipping 2024 replied.
# This is NOT the photodynamical (LUNA + nested sampling) analysis. It is a cheaper frequentist
# version of the same logic, run identically on the real transits and on injections:
#   1. local quadratic detrend of Kepler PDCSAP flux around each transit (search window masked);
#   2. joint planet-only transit fit (batman, per-transit mid-times so TTVs are absorbed);
#   3. search the residuals for one extra box-shaped dip per transit (moon transit), with a
#      shared depth and free offset within +-W days of each planet transit; statistic = delta chi^2.
#   4. False-positive rate = fraction of planet-only injections at random out-of-transit times
#      whose delta chi^2 >= the real one.
#   5. Extension: inject planet + moon of the claimed size and see what delta chi^2 a real moon
#      of that size would give in this light curve.
# Data: Kepler long cadence PDCSAP from MAST via lightkurve. CPU only, fixed seeds.
import numpy as np, json, time, sys, itertools
import batman
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R_EARTH_IN_RSUN = 0.009168
TARGETS = {
  'Kepler-1708': dict(kic=7906827, period=737.11, tcs=[772.2, 1509.3], rstar=1.117,
                      moon_re=2.6, dur=0.8),
  'Kepler-1625': dict(kic=4760478, period=287.3789, tcs=[636.21, 1210.97, 1498.35], rstar=1.79,
                      moon_re=4.0, dur=0.8),
}
import os
W = float(os.environ.get("MOON_W", 1.5))        # moon search half-window (days) beyond mid-transit; covers ~12-40 planet radii here
D = 6.0        # half-width of data used per event (days)
STEP = 0.02    # offset grid step (days, ~29 min, about one long cadence)
LD = [0.40, 0.25]
EXPT = 0.0204340  # Kepler long cadence exposure (days)
N_INJ = int(sys.argv[1]) if len(sys.argv) > 1 else 300

def tmodel(t, t0, ror, aRs, b, per):
    p = batman.TransitParams(); p.t0 = t0; p.per = per; p.rp = ror; p.a = aRs
    p.inc = np.degrees(np.arccos(np.clip(b / aRs, 0, 1))); p.ecc = 0.; p.w = 90.; p.u = LD; p.limb_dark = 'quadratic'
    return batman.TransitModel(p, t, supersample_factor=5, exp_time=EXPT).light_curve(p)

def cut_event(t, f, tc, halfmask):
    m = np.abs(t - tc) < D
    tt, ff = t[m], f[m]
    oot = np.abs(tt - tc) > halfmask
    if oot.sum() < 60 or (tt[oot] < tc).sum() < 20 or (tt[oot] > tc).sum() < 20 or (~oot).sum() < 0.7 * 2 * halfmask / 0.02043:
        return None
    c = np.polyfit(tt[oot] - tc, ff[oot], 2); base = np.polyval(c, tt - tc)
    fn = ff / base; sig = np.std(fn[oot])
    return tt, fn, sig

def analyse(events, per, init, rng_grid=None):
    """events: list of (t, f_norm, sigma, tc_guess). Returns delta chi2, best depth, fit."""
    n = len(events)
    def resid(x):
        ror, aRs, b = x[n], x[n + 1], x[n + 2]
        return np.concatenate([(e[1] - tmodel(e[0], x[i], ror, aRs, b, per)) / e[2] for i, e in enumerate(events)])
    x0 = np.array([e[3] for e in events] + list(init))
    lo = [e[3] - 0.3 for e in events] + [0.01, 20, 0.0]; hi = [e[3] + 0.3 for e in events] + [0.3, 2000, 0.95]
    fit = least_squares(resid, np.clip(x0, lo, hi), bounds=(lo, hi), x_scale='jac')
    x = fit.x; ror, aRs, b = x[n:]
    # duration of the planet transit from the model (points below 1)
    tt = np.linspace(-2, 2, 4001); dur = np.ptp(tt[tmodel(tt, 0, ror, aRs, b, per) < 1 - 1e-7]) if ror > 0 else 0.5
    offs = np.arange(-W, W + 1e-9, STEP)
    A, B = [], []
    for i, e in enumerate(events):
        r = e[1] - tmodel(e[0], x[i], ror, aRs, b, per)
        a_i, b_i = [], []
        for o in offs:
            m = np.abs(e[0] - (x[i] + o)) < dur / 2
            a_i.append(np.sum(-r[m]) / e[2] ** 2); b_i.append(max(m.sum(), 1) / e[2] ** 2)
        A.append(np.array(a_i)); B.append(np.array(b_i))
    # joint shared-depth box: dchi2 = (sum a)^2 / sum b, depth = sum a / sum b > 0
    grids_a = sum(np.ix_(*A)); grids_b = sum(np.ix_(*B))
    dchi = np.where(grids_a > 0, grids_a ** 2 / grids_b, 0.)
    j = np.unravel_index(np.argmax(dchi), dchi.shape)
    return dict(dchi2=float(dchi[j]), depth_ppm=float(grids_a[j] / grids_b[j] * 1e6),
                offsets=[float(offs[k]) for k in j], ror=float(ror), aRs=float(aRs), b=float(b), dur=float(dur),
                x=x.tolist())

def run_target(name, cfg, seed=0):
    rng = np.random.default_rng(seed)
    t, f, fe = np.load(f'data/kic{cfg["kic"]}_lc.npy'); f = f / np.median(f)
    halfmask = cfg['dur'] / 2 + W
    evs = []
    for tc in cfg['tcs']:
        c = cut_event(t, f, tc, halfmask); evs.append((*c, tc))
    init = [0.07, 300, 0.3]
    real = analyse(evs, cfg['period'], init)
    print(name, 'real', {k: real[k] for k in ['dchi2', 'depth_ppm', 'offsets', 'ror', 'aRs', 'b', 'dur']}, flush=True)
    xr = real['x']; n = len(evs); ror, aRs, b = xr[n:]
    # candidate injection times: away from real transits, with enough data
    far = np.min(np.abs(t[:, None] - np.array(cfg['tcs'])[None]), 1) > D + 2
    pool = t[far][::5]
    moon_ror = cfg['moon_re'] * R_EARTH_IN_RSUN / cfg['rstar']
    def one_inj(with_moon):
        for _ in range(200):
            tcs = np.sort(rng.choice(pool, n, replace=False))
            if n > 1 and np.min(np.diff(tcs)) < 2 * D + 1: continue
            fi = f.copy(); evi = []; ok = True
            for tc in tcs:
                m = np.abs(t - tc) < D
                fi[m] = f[m] * tmodel(t[m], tc, ror, aRs, b, cfg['period'])
                if with_moon:
                    o = rng.uniform(-W + real['dur'] / 2, W - real['dur'] / 2)
                    fi[m] = fi[m] * tmodel(t[m], tc + o, moon_ror, aRs, b, cfg['period'])
                c = cut_event(t, fi, tc, halfmask)
                if c is None: ok = False; break
                evi.append((*c, tc))
            if ok: return analyse(evi, cfg['period'], [ror, aRs, b])
        raise RuntimeError('no valid injection window')
    null = [one_inj(False)['dchi2'] for _ in range(N_INJ)]
    moon = [one_inj(True)['dchi2'] for _ in range(max(N_INJ // 3, 50))]
    null = np.array(null); moon = np.array(moon)
    k_ = int(np.sum(null >= real['dchi2']))
    out = dict(real=real, n_null=len(null), n_null_ge_real=k_, fpp=k_ / len(null),
               fpp_upper95=float(min(1, (k_ + 3.0) / len(null))) if k_ == 0 else None,
               null_dchi2_pct=dict(zip(['50', '90', '99'], np.percentile(null, [50, 90, 99]).round(2).tolist())),
               moon_ror_injected=moon_ror, moon_depth_ppm_approx=float(moon_ror ** 2 * 1e6),
               moon_inj_dchi2_pct=dict(zip(['10', '50', '90'], np.percentile(moon, [10, 50, 90]).round(2).tolist())),
               moon_inj_frac_below_real=float(np.mean(moon <= real['dchi2'])), n_moon_inj=len(moon))
    print(name, {k: v for k, v in out.items() if k != 'real'}, flush=True)
    return out, evs, null, moon

if __name__ == '__main__':
    t0 = time.time(); res = {'W_days': W, 'step_days': STEP, 'n_inj': N_INJ, 'ld_quadratic': LD}
    fig, axes = plt.subplots(2, 4, figsize=(17, 7))
    for row, (name, cfg) in enumerate(TARGETS.items()):
        out, evs, null, moon = run_target(name, cfg, seed=row)
        res[name] = out; real = out['real']; n = len(evs); ror, aRs, b = real['x'][n:]
        for i, e in enumerate(evs[:3]):
            ax = axes[row, i]; tc = real['x'][i]
            ax.plot(e[0] - tc, e[1], '.', ms=2, c='0.5')
            ax.plot(e[0] - tc, tmodel(e[0], tc, ror, aRs, b, cfg['period']), 'r-', lw=1)
            o = real['offsets'][i]; ax.axvspan(o - real['dur'] / 2, o + real['dur'] / 2, color='C0', alpha=.15)
            ax.set_xlim(-3, 3); ax.set_title(f'{name} transit {i+1} (blue = best extra dip)', fontsize=9)
        ax = axes[row, 3]
        ax.hist(null, 40, alpha=.6, label='planet-only injections'); ax.hist(moon, 40, alpha=.6, label='planet+moon injections')
        ax.axvline(real['dchi2'], c='k', label='real data'); ax.set_xlabel('delta chi^2 of extra dip'); ax.legend(fontsize=7)
        ax.set_title(f'{name}: FPP {out["fpp"]:.3f}', fontsize=9)
        if n == 2: axes[row, 2].axis('off')
    plt.tight_layout(); plt.savefig('figures/exomoon.png' if W == 1.5 else f'figures/exomoon_W{W}.png', dpi=110)
    res['runtime_s'] = round(time.time() - t0, 1); json.dump(res, open('exomoon_results.json' if W == 1.5 else f'exomoon_results_W{W}.json', 'w'), indent=1)
    print('done', res['runtime_s'])
