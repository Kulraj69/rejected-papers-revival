# Fuller replication: photodynamical planet+moon fit of Kepler-1708 b on CPU, to compare Bayes factors
# directly with Kipping et al. 2022 (Nat Astron 6, 367) and Heller & Hippke 2024 (Nat Astron 8, 193).
# Published numbers: Kipping 2022, 2 ln B_mp = 4.95 (ln B = 2.5, MultiNest + LUNA, "11.9-fold");
# Heller & Hippke 2024, -4 <~ 2 ln B_mp <~ 2.8 depending on detrending (UltraNest + Pandora);
# Kipping 2024 reply: ln B ~ 2.5 (MultiNest) and ~3.1 (Savage-Dickey) on Heller & Hippke's light curve.
# Tool: pandoramoon (Hippke & Heller's open photodynamical model) with its own nested sampler, CPU only.
# UltraNest itself does not build on this box (no Python headers); Pandora's sampler is its documented
# replacement. Priors: pandoramoon.default_priors scaled to the planet (moon radius 0.1-0.7 r_p,
# moon period up to ~0.48 Hill radii, moon mass 0-0.5 M_p). The Bayes factor depends on these priors.
# Usage: python moonfit_1708.py <variant>   variants: default, win3, win6, cosine
import numpy as np, json, sys, time, os
import pandoramoon as pandora

VARIANTS = {  # wotan detrending around the transits (mask and window in units of T14)
  'default': dict(method='biweight', mask=1.0, window=4.0),
  'win3':    dict(method='biweight', mask=1.0, window=3.0),
  'win6':    dict(method='biweight', mask=1.5, window=6.0),
  'cosine':  dict(method='cosine',   mask=1.0, window=4.0),
  'nobeta':  dict(method='biweight', mask=1.0, window=4.0, inflate_beta=False),  # errors = white scatter only
}
SEED = 42
var = sys.argv[1] if len(sys.argv) > 1 else 'default'; cfg = VARIANTS[var]
accuracy = os.environ.get('ACCURACY', 'medium')
t, f, fe = np.load('data/kic7906827_lc.npy'); f = f / np.median(f)
T0, P, T14 = 772.1854, 737.1084, 0.81           # from the box-search fit in exomoon_repro.py
R_SUN, M_SUN = 6.957e8, 1.989e30
priors = pandora.default_priors(t0_bary=T0, per_bary=P, r_planet=0.0842, per_bary_err=0.01,
                                R_star=1.117 * R_SUN, M_star=1.088 * M_SUN)
lc = pandora.prepare_lightcurve(t, f, t0=T0, period=P, duration=T14, mask=cfg['mask'], window=cfg['window'],
                                method=cfg['method'], priors=priors,
                                inflate_beta=cfg.get('inflate_beta', True))
like = pandora.Likelihood(lc['time'], lc['flux'], lc['flux_err'], epoch_distance=P)
print(var, 'points', len(lc['time']), 'beta', round(float(lc['beta']), 3), 'sigma_ppm', round(float(lc['sigma']) * 1e6, 1),
      'moon_reach_d', round(float(lc['moon_reach']), 2), 'epochs', lc['epochs'], flush=True)
t0 = time.time()
det = pandora.detect(like, priors, seed=SEED)
t_det = time.time() - t0
print(var, 'detect dlnz', det['dlnz'], '+-', det['dlnz_err'], 'candidate', det['candidate'], flush=True)
t0 = time.time()
ns = pandora.NestedSampler(like, priors, model='moon', seed=SEED, log_dir=None)
res = ns.run(accuracy=accuracy, progress=False)
t_fit = time.time() - t0
def g(k):
    v = res.get(k) if isinstance(res, dict) else None
    return float(v) if isinstance(v, (int, float, np.floating)) else v
keys = [k for k in res.keys()] if isinstance(res, dict) else []
out = dict(variant=var, detrend=cfg, accuracy=accuracy, seed=SEED, n_points=int(len(lc['time'])),
           beta=float(lc['beta']), sigma_ppm=float(lc['sigma']) * 1e6, moon_reach_d=float(lc['moon_reach']),
           detect=dict(dlnz=float(det['dlnz']), dlnz_err=float(det['dlnz_err']), candidate=bool(det['candidate']),
                       jackknife={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in det['jackknife'].items()},
                       cpu_s=round(t_det, 1)),
           fit_wall_s=round(t_fit, 1))
out.update(logz_moon=float(res['logz']), logzerr_moon=float(res['logzerr']), logz_planet=float(res['planet']['logz']),
           logzerr_planet=float(res['planet']['logzerr']), dlogz=float(res['dlogz']), dlogzerr=float(res['dlogzerr']),
           two_lnB=2 * float(res['dlogz']), checks_passed_moon=bool(res.get('passed', False)),
           checks_passed_planet=bool(res['planet'].get('passed', False)))
pm = res['posterior']; names = res['paramnames']
out['posterior_moon'] = {n: dict(median=float(pm['median'][j]), lo=float(pm['errlo'][j]), hi=float(pm['errup'][j]))
                         for j, n in enumerate(names)}
best_m = ns.parameters(); best_p = ns.parameters(model='planet')
out['best_moon'] = {k: float(v) for k, v in best_m.items()}
jk = pandora.epoch_jackknife(like, best_m, best_p)
out['full_jackknife'] = {k: (v.tolist() if isinstance(v, np.ndarray) else (float(v) if isinstance(v, (np.floating,)) else v)) for k, v in jk.items()}
rs_m = pandora.search.residual_scatter(like, best_m); out['chi2_per_n_moon'] = [float(x) for x in rs_m]
np.savez(f'moonfit_{var}_lc.npz', time=lc['time'], flux=lc['flux'], flux_err=lc['flux_err'],
         model_moon=pandora.search.model_flux(like, best_m), model_planet=pandora.search.model_flux(like, best_p))
json.dump(out, open(f'moonfit_1708_{var}.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if k not in ('best_moon', 'posterior_moon')}, indent=1, default=str))
