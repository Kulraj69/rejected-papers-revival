# Downloads Kepler long-cadence PDCSAP light curves from MAST (free, no account) for the
# exomoon replication, keeps quality == 0 cadences, saves time/flux/flux_err as .npy.
import lightkurve as lk, numpy as np
for kic in [7906827, 4760478]:  # Kepler-1708, Kepler-1625
    sr = lk.search_lightcurve(f'KIC {kic}', mission='Kepler', author='Kepler', cadence='long')
    lc = sr.download_all(download_dir='data/mast', flux_column='pdcsap_flux').stitch().remove_nans()
    lc = lc[lc.quality == 0]
    val = lambda q: np.asarray(q.value.filled(np.nan) if hasattr(q.value, 'filled') else q.value, float)
    a = np.vstack([val(lc.time), val(lc.flux), val(lc.flux_err)]); a = a[:, np.isfinite(a).all(0)]
    np.save(f'data/kic{kic}_lc.npy', a); print(kic, len(sr), 'quarters', a.shape[1], 'cadences')
