# Replication: "On the Patterns Observed in Kepler Multi-planet Systems" (Wei Zhu 2020, AJ 159, 188)
# Contested claim: the "peas in a pod" size correlation between adjacent Kepler planets
# (Weiss et al. 2018, r = 0.65 for 909 CKS planets) is largely a detection bias. Zhu resamples
# transit S/N instead of radius and gets r ~ 0.50, close to but below the observed value.
# Rebuttal: Weiss & Petigura 2020 (ApJL 893, L1) say a detectability-aware radius shuffle
# rules out the bias explanation.
# Data: NASA Exoplanet Archive cumulative KOI table (not CKS; radii are DR25-era, less precise),
# non-false-positive KOIs in systems with >= 2 such planets. CPU only, numpy, fixed seeds.
import numpy as np, pandas as pd, json, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t0 = time.time(); rng = np.random.default_rng(0)
SNR_MIN, NSIM = 10.0, 2000
k = pd.read_csv('data/koi_cumulative.csv')
k = k[(k.koi_disposition != 'FALSE POSITIVE') & (k.koi_prad > 0.5) & (k.koi_prad < 16)
      & (k.koi_model_snr >= SNR_MIN) & (k.koi_impact < 0.9) & (k.koi_period < 300)]
k = k.dropna(subset=['koi_prad', 'koi_model_snr', 'koi_period'])
nper = k.groupby('kepid').kepid.transform('size'); k = k[nper >= 2].sort_values(['kepid', 'koi_period'])
sys_ids = k.kepid.values; R = k.koi_prad.values; S = k.koi_model_snr.values
same = sys_ids[1:] == sys_ids[:-1]; i_in, i_out = np.where(same)[0], np.where(same)[0] + 1
print(f'{len(k)} planets in {len(np.unique(sys_ids))} systems, {len(i_in)} adjacent pairs')

def pear(a, b): return float(np.corrcoef(a, b)[0, 1])
def stats(Rv): 
    la, lb = np.log10(Rv[i_in]), np.log10(Rv[i_out])
    return pear(la, lb), float(np.mean(Rv[i_out] > Rv[i_in]))
r_obs, frac_outer_larger = stats(R)
print(f'observed: r(logR_j, logR_j+1) = {r_obs:.3f}, outer larger in {frac_outer_larger:.3f} of pairs')

# Null 1 (W18-style, no detection model): draw radii from the pooled distribution.
null_naive = np.array([stats(rng.choice(R, len(R)))[0] for _ in range(NSIM)])
# Null 2 (Zhu 2020): draw S/N from the pooled S/N distribution, R' = R * sqrt(S'/S).
# Transit S/N scales with depth, i.e. R^2, at fixed star and period.
null_snr = np.empty(NSIM); null_snr_ord = np.empty(NSIM)
for t in range(NSIM):
    Sp = rng.choice(S, len(S)); r_, f_ = stats(R * np.sqrt(Sp / S)); null_snr[t] = r_; null_snr_ord[t] = f_
# Null 3 (extension, detectability-aware radius shuffle in the spirit of Weiss & Petigura 2020):
# draw R' from the pool, keep it only if the planet would still be detected (S' >= SNR_MIN).
def det_shuffle():
    Rp = rng.choice(R, len(R)); bad = S * (Rp / R) ** 2 < SNR_MIN
    while bad.any():
        Rp[bad] = rng.choice(R, bad.sum()); bad = S * (Rp / R) ** 2 < SNR_MIN
    return Rp
null_det = np.empty(NSIM); null_det_ord = np.empty(NSIM)
for t in range(NSIM):
    r_, f_ = stats(det_shuffle()); null_det[t] = r_; null_det_ord[t] = f_
# Extension 2: partial correlation controlling for each planet's own radius detection limit
# R_min = R * sqrt(SNR_MIN / S). If the correlation is threshold-driven, this should collapse.
lmin = np.log10(R * np.sqrt(SNR_MIN / S))
la, lb = np.log10(R[i_in]), np.log10(R[i_out])
Z = np.column_stack([np.ones(len(i_in)), lmin[i_in], lmin[i_out]])
ra = la - Z @ np.linalg.lstsq(Z, la, rcond=None)[0]; rb = lb - Z @ np.linalg.lstsq(Z, lb, rcond=None)[0]
r_partial = pear(ra, rb); r_lim = pear(lmin[i_in], lmin[i_out])
# Bootstrap CI on observed r and partial r (resample systems).
uniq = np.unique(sys_ids); pair_sys = sys_ids[i_in]; boot = []; bootp = []
idx_by_sys = {s: np.where(pair_sys == s)[0] for s in uniq}
for _ in range(1000):
    ss = rng.choice(uniq, len(uniq)); ii = np.concatenate([idx_by_sys[s] for s in ss])
    boot.append(pear(la[ii], lb[ii])); bootp.append(pear(ra[ii], rb[ii]))
def z(obs, null): return float((obs - null.mean()) / null.std())
res = dict(n_planets=int(len(k)), n_systems=int(len(uniq)), n_pairs=int(len(i_in)), snr_min=SNR_MIN, nsim=NSIM,
  paper=dict(W18_r=0.65, Zhu_snr_bootstrap_r=0.50),
  r_obs=r_obs, r_obs_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
  frac_outer_larger_obs=frac_outer_larger,
  null_naive_radius=dict(mean=float(null_naive.mean()), sd=float(null_naive.std()), z=z(r_obs, null_naive)),
  null_zhu_snr=dict(mean=float(null_snr.mean()), sd=float(null_snr.std()), z=z(r_obs, null_snr),
                    p=float(np.mean(null_snr >= r_obs)), frac_outer_larger_mean=float(null_snr_ord.mean())),
  null_detectable_radius=dict(mean=float(null_det.mean()), sd=float(null_det.std()), z=z(r_obs, null_det),
                    p=float(np.mean(null_det >= r_obs)), frac_outer_larger_mean=float(null_det_ord.mean())),
  r_between_detection_limits=r_lim, r_partial_given_limits=r_partial,
  r_partial_ci95=[float(np.percentile(bootp, 2.5)), float(np.percentile(bootp, 97.5))],
  share_of_r_explained_by_zhu_null=float(null_snr.mean() / r_obs))
print(json.dumps({kk: v for kk, v in res.items()}, indent=1))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].loglog(R[i_in], R[i_out], '.', ms=3, alpha=.5); ax[0].plot([.5, 16], [.5, 16], 'k:')
ax[0].set_xlabel('R_j (Earth radii)'); ax[0].set_ylabel('R_j+1 (outer neighbour)'); ax[0].set_title(f'Adjacent Kepler planets, r = {r_obs:.2f}')
for arr, lab in [(null_naive, 'radius shuffle'), (null_snr, 'S/N shuffle (Zhu)'), (null_det, 'detectable radius shuffle')]:
    ax[1].hist(arr, 40, alpha=.6, label=lab)
ax[1].axvline(r_obs, c='k', label='observed'); ax[1].set_xlabel('Pearson r of log radii'); ax[1].legend(fontsize=8)
ax[1].set_title(f'{NSIM} simulations per null')
plt.tight_layout(); plt.savefig('figures/peas.png', dpi=120)
res['runtime_s'] = round(time.time() - t0, 1); json.dump(res, open('peas_results.json', 'w'), indent=1)
