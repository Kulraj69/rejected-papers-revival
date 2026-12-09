# Replication: "Automatic Classification of Kepler Planetary Transit Candidates"
# (McCauliff, Jenkins, Catanzarite et al. 2015, ApJ 806, 6; arXiv:1408.1496)
# Claim tested: a random forest on Kepler pipeline (DV) attributes sorts threshold crossing
# events (TCEs) into planet candidate (PC), astrophysical false positive (AFP) and
# non-transiting phenomenon (NTP) with 5.85% overall error and 2.81% error when AFP/NTP
# confusions are ignored (Table 4), out-of-bag error 2.19%.
# Data: NASA Exoplanet Archive q1_q17_dr24_tce (20,367 TCEs, 15,737 with autovetter training
# labels). The paper used the Q1-Q12/Q1-Q16 training set; DR24 is the closest public labelled
# table, so numbers are compared in spirit, not to the decimal.
# CPU only, scikit-learn, fixed seeds.
import numpy as np, pandas as pd, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SEEDS = [0, 1, 2]
t0 = time.time()
d = pd.read_csv('data/dr24_tce.csv')
# Feature set: numeric pipeline attributes only. Dropped: identifiers, sky position, epochs,
# anything derived from vetting (tce_nkoi = number of KOIs on the star, av_* = autovetter
# outputs), all-NaN columns.
drop = {'kepid', 'ra', 'dec', 'tce_nkoi', 'tce_plnt_num', 'tce_time0bk', 'tce_time0bk_err',
        'tce_time0', 'tce_time0_err', 'tcet_time0bk', 'tcet_time0bk_err', 'tcet_time0',
        'tcet_time0_err', 'tce_quarters'}
feats = [c for c in d.columns if d[c].dtype != object and c not in drop
         and not c.startswith('av_') and d[c].notna().any()]
lab = d[d.av_training_set.isin(['PC', 'AFP', 'NTP'])].reset_index(drop=True)
X = lab[feats].astype(float).values
X = np.where(np.isfinite(X), X, np.nan)
y = lab.av_training_set.values
med = np.nanmedian(X, 0); Xf = np.where(np.isnan(X), med, X)
print(f'{len(lab)} labelled TCEs, {len(feats)} features', dict(zip(*np.unique(y, return_counts=True))))

def errs(ytrue, ypred):
    overall = float(np.mean(ytrue != ypred))
    pc_err = float(np.mean((ytrue == 'PC') != (ypred == 'PC')))  # AFP<->NTP confusions ignored
    pc_recall = float(np.mean(ypred[ytrue == 'PC'] == 'PC'))
    pc_prec = float(np.mean(ytrue[ypred == 'PC'] == 'PC'))
    return dict(overall_err=overall, pc_vs_rest_err=pc_err, pc_recall=pc_recall, pc_precision=pc_prec)

res = {'paper': {'overall_err': 0.0585, 'pc_vs_rest_err': 0.0281, 'oob_err_reported': 0.0219},
       'n_labelled': int(len(lab)), 'n_features': len(feats), 'features': feats}
res['archive_autovetter_preds_on_training_set'] = errs(y, lab.av_pred_class.values)

# 1. Main replication: random forest, out-of-bag error (paper's metric), 3 seeds.
rf_runs = []; imps = []
for s in SEEDS:
    rf = RandomForestClassifier(n_estimators=1000, oob_score=True, n_jobs=-1, random_state=s,
                                min_samples_leaf=1, max_features='sqrt')
    rf.fit(Xf, y)
    oob_pred = rf.classes_[np.argmax(rf.oob_decision_function_, 1)]
    e = errs(y, oob_pred); e['seed'] = s; rf_runs.append(e); imps.append(rf.feature_importances_)
    print('RF seed', s, e)
res['rf_oob'] = rf_runs
imp = np.mean(imps, 0); order = np.argsort(-imp)
res['top_features'] = [(feats[i], float(imp[i])) for i in order[:15]]
last_rf, last_oob = rf, oob_pred

# 2. Extension A: how small can the model be? 5-fold CV, seed 0.
skf = StratifiedKFold(5, shuffle=True, random_state=0)
small = {}
models = {
  'logistic_all_features': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
  'tree_depth4': DecisionTreeClassifier(max_depth=4, random_state=0),
  'rf_top5_features': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
  'rf_100_trees_all': RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0),
}
Xlog = np.sign(Xf) * np.log1p(np.abs(Xf))  # heavy-tailed attributes; helps the linear model only
for name, m in models.items():
    Xin = Xf[:, order[:5]] if name == 'rf_top5_features' else (Xlog if name.startswith('logistic') else Xf)
    p = cross_val_predict(m, Xin, y, cv=skf, n_jobs=1)
    small[name] = errs(y, p); print(name, small[name])
res['small_models_5fold'] = small
res['top5_features_used'] = [feats[i] for i in order[:5]]

# 3. Extension B: error vs orbital period (paper warns of long-period degradation).
bins = [0.5, 3, 10, 30, 100, 300, 730]
P = lab.tce_period.values; byP = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (P >= lo) & (P < hi)
    e = errs(y[m], last_oob[m]); e.update(lo=lo, hi=hi, n=int(m.sum()), n_pc=int((y[m] == 'PC').sum())); byP.append(e)
    print(f'P {lo}-{hi}d n={m.sum()}', {k: round(v, 3) for k, v in e.items() if isinstance(v, float)})
res['oob_by_period'] = byP

# 4. Extension C: out-of-sample truth check. Score the 4,630 unlabelled (UNK) TCEs and compare
# with the later cumulative KOI dispositions (CONFIRMED / FALSE POSITIVE), which did not exist
# as training labels at DR24.
unk = d[d.av_training_set == 'UNK'].reset_index(drop=True)
Xu = unk[feats].astype(float).values; Xu = np.where(np.isfinite(Xu), Xu, np.nan); Xu = np.where(np.isnan(Xu), med, Xu)
pu = last_rf.predict(Xu)
koi = pd.read_csv('data/koi_cumulative.csv')
koi = koi[koi.koi_disposition.isin(['CONFIRMED', 'FALSE POSITIVE'])]
mrg = unk.assign(rf_pred=pu).merge(koi[['kepid', 'koi_period', 'koi_disposition', 'koi_fpflag_nt']], on='kepid')
mrg = mrg[np.abs(mrg.tce_period / mrg.koi_period - 1) < 0.001]  # same signal
truth_pc = (mrg.koi_disposition == 'CONFIRMED').values; pred_pc = (mrg.rf_pred == 'PC').values
avpred_pc = (mrg.av_pred_class == 'PC').values
res['unk_vs_later_koi'] = dict(
    n_matched=int(len(mrg)), n_confirmed=int(truth_pc.sum()), n_fp=int((~truth_pc).sum()),
    rf_acc=float(np.mean(truth_pc == pred_pc)),
    rf_confirmed_recall=float(pred_pc[truth_pc].mean()) if truth_pc.any() else None,
    rf_fp_rejection=float((~pred_pc[~truth_pc]).mean()) if (~truth_pc).any() else None,
    archive_av_acc=float(np.mean(truth_pc == avpred_pc)),
    majority_baseline=float(max(truth_pc.mean(), 1 - truth_pc.mean())))
print('UNK check', res['unk_vs_later_koi'])

# Figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
k = 15; ax[0].barh([feats[i] for i in order[:k]][::-1], imp[order[:k]][::-1]); ax[0].set_title('RF feature importance (mean of 3 seeds)')
mid = [np.sqrt(b['lo'] * b['hi']) for b in byP]
ax[1].semilogx(mid, [b['overall_err'] for b in byP], 'o-', label='overall error')
ax[1].semilogx(mid, [b['pc_vs_rest_err'] for b in byP], 's-', label='PC vs rest error')
ax[1].axhline(0.0585, ls=':', c='C0'); ax[1].axhline(0.0281, ls=':', c='C1')
ax[1].set_xlabel('TCE period (days)'); ax[1].set_ylabel('OOB error'); ax[1].legend(); ax[1].set_title('Error by period (dotted = paper)')
plt.tight_layout(); plt.savefig('figures/autovetter.png', dpi=120)
res['runtime_s'] = round(time.time() - t0, 1)
json.dump(res, open('autovetter_results.json', 'w'), indent=1)
print('done', res['runtime_s'], 's')
