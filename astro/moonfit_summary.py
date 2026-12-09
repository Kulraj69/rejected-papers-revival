# Collects the moonfit_1708_<variant>.json results into moonfit_1708_results.json and draws figures/moonfit_1708.png
import json, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
V = ['default', 'win3', 'win6', 'cosine', 'nobeta']
R = {v: json.load(open(f'moonfit_1708_{v}.json')) for v in V if glob.glob(f'moonfit_1708_{v}.json')}
summ = {v: dict(two_lnB=r['two_lnB'], dlogz=r['dlogz'], dlogzerr=r['dlogzerr'], detect_dlnz=r['detect']['dlnz'],
                beta=r['beta'], sigma_ppm=r['sigma_ppm'], jackknife_dchi2_epochs=r['full_jackknife']['dchi2_epochs'],
                jackknife_passed=r['full_jackknife']['passed'], fit_wall_s=r['fit_wall_s'],
                r_moon_Re=r['posterior_moon']['r_moon']['median'] * r['posterior_moon'].get('R_star', {}).get('median', 1.117 * 6.957e8) / 6.371e6
                if 'r_moon' in r['posterior_moon'] else None)
        for v, r in R.items()}
out = dict(published=dict(kipping2022_two_lnB=4.95, heller_hippke2024_two_lnB_range=[-4, 2.8], kipping2024_lnB_multinest=2.5,
                          kipping2024_lnB_savage_dickey=3.1, claimed_moon_radius_Re=2.6), variants=summ)
# The cosine variant hit the 25-minute cap (sampler kept doubling chain length). Interim numbers from
# moonfit_log_cosine.txt, not converged: planet lnZ -480.458 +- 0.022 (importance sampling, converged);
# moon lnZ moved between -481.69 and -482.25 across the sampler's checks.
out['capped'] = dict(cosine=dict(status='capped at 1500 s wall, not converged', logz_planet=-480.458,
                                 logz_moon_range=[-482.25, -481.69], two_lnB_range=[2 * (-482.25 + 480.458), 2 * (-481.69 + 480.458)]))
json.dump(out, open('moonfit_1708_results.json', 'w'), indent=1)
for v, s in summ.items(): print(v, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in s.items()})
fig, ax = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
z = np.load('moonfit_default_lc.npz'); t = z['time']
P = 737.1084; T0 = 772.1854
for i, a in enumerate(ax[:2]):
    tc = T0 + i * P; m = np.abs(t - tc) < 3
    a.plot(t[m] - tc, z['flux'][m], '.', c='0.6', ms=3)
    a.plot(t[m] - tc, z['model_planet'][m], 'b-', lw=1, label='planet only (best fit)')
    a.plot(t[m] - tc, z['model_moon'][m], 'r-', lw=1, label='planet + moon (best fit)')
    a.set_xlabel('days from transit'); a.set_title(f'Kepler-1708 b transit {i+1}, biweight 4 T14 detrending', fontsize=9); a.legend(fontsize=7)
names = list(summ); vals = [summ[v]['two_lnB'] for v in names]; errs = [2 * summ[v]['dlogzerr'] for v in names]
ax[2].errorbar(range(len(names)), vals, yerr=errs, fmt='o', c='k', label='this work (Pandora + nested sampling)')
ax[2].axhline(4.95, c='r', ls='--', label='Kipping 2022: 4.95'); ax[2].axhspan(-4, 2.8, color='C0', alpha=.15, label='Heller & Hippke 2024: -4 to 2.8')
lo, hi = out['capped']['cosine']['two_lnB_range']
ax[2].plot([len(names)] * 2, [lo, hi], 'k:', lw=3, label='cosine (capped, unconverged range)')
names = names + ['cosine*']
ax[2].axhline(0, c='0.5', lw=.5); ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels(names)
ax[2].set_ylabel('2 ln B (moon vs planet only)'); ax[2].legend(fontsize=7); ax[2].set_title('Bayes factor by detrending variant', fontsize=9)
plt.tight_layout(); plt.savefig('figures/moonfit_1708.png', dpi=120)
