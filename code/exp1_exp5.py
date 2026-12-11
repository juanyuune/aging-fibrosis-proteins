"""Experiment 1: is there an aging-specific signal among ECM-annotated proteins (Class B vs Overlap)?
Experiment 5: cluster-bootstrap 95% CIs and paired differences for the headline comparisons.
Run from the Fibrosis/fasta folder:
    python ../code/exp1_exp5.py --features esm2_650M_labeled.npz --mcnn mcnn_all --boot 500
Needs pipeline.py, the dataset, the .clstr, the mean-pooled ESM-2 .npz and the saved MCNN predictions (mcnn_all/oof_repeat0..9.npy).
How it works
 - Predictions are the same cluster-grouped, 10-repeat out-of-fold predictions used in Table 3 (linear models are refit here with the
   same folds; MCNN predictions are read from disk).
 - Confidence intervals: proteins are resampled by CD-HIT cluster (whole clusters, with replacement), the statistic is recomputed
   (mean over the 10 repeats), and the 2.5th/97.5th percentiles are reported. Paired differences use the same resampled clusters.
 - 1a: Class B vs Overlap from the 3-class models' probabilities, score = P(Overlap) / (P(Overlap) + P(B)), proteins with y in {B, Overlap}.
 - 1b: dedicated B-vs-Overlap classifiers trained only on the 136 ECM-annotated proteins (grouped 5-fold, 10 repeats). No MCNN here.
Settings (500 bootstrap draws, 10 repeats) are proposals fixed before looking at results.
"""
import os, sys, argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.getcwd())
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument('--features', required=True); ap.add_argument('--mcnn', required=True)
ap.add_argument('--boot', type=int, default=500); ap.add_argument('--repeats', type=int, default=10)
a = ap.parse_args(); R = a.repeats
df, lab, y, grp = P.load()
Xs, sp = P.seq_feats(lab); terms, vocab = P.loc_vocab(lab); Xa = P.ann_feats(lab, terms, vocab, sp)
z = np.load(a.features, allow_pickle=True)
E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
assert not np.isnan(E).any()
folds = P.make_folds(y, grp, range(R))

def oof_all(X):
    out = []
    for s, f in folds.items():
        o = np.zeros((len(y), 3))
        for k in range(P.N_SPLITS):
            tr, te = f != k, f == k
            o[te] = P.clf().fit(X[tr], y[tr]).predict_proba(X[te])
        out.append(o)
    return np.array(out)                                   # (repeats, N, 3)

models = {'SP+length+composition': oof_all(Xs), 'Annotation (UniProt location)': oof_all(Xa), 'ESM-2, linear classifier': oof_all(E)}
models['ESM-2, MCNN'] = np.array([np.load(f'{a.mcnn}/oof_repeat{s}.npy') for s in range(R)])
assert models['ESM-2, MCNN'].shape == (R, len(y), 3), models['ESM-2, MCNN'].shape
names = list(models)

def boot_indices(groups, B, seed):
    cl = np.unique(groups); members = {c: np.where(groups == c)[0] for c in cl}; rs = np.random.RandomState(seed)
    for _ in range(B): yield np.concatenate([members[c] for c in rs.choice(cl, len(cl))])

def summarize(point, draws, labels, title):
    """point: (n_models, n_stats); draws: (B, n_models, n_stats)"""
    lo, hi = np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)
    return point, lo, hi

# ---------------- Experiment 5: 3-class headline statistics with cluster-bootstrap CIs ----------------
STATS = ['3-class MCC', 'AUC Class A', 'AUC Class B', 'AUC Overlap', 'AUC macro']
def stats3(idx):
    yy = y[idx]; out = np.zeros((len(names), len(STATS)))
    for m, n in enumerate(names):
        v = []
        for r in range(R):
            o = models[n][r][idx]; au = [roc_auc_score(yy == c, o[:, c]) for c in range(3)]
            v.append([matthews_corrcoef(yy, o.argmax(1))] + au + [np.mean(au)])
        out[m] = np.mean(v, 0)
    return out
point = stats3(np.arange(len(y)))
draws = np.array([stats3(i) for i in boot_indices(grp, a.boot, 0)])
lo, hi = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
rows = [[n, STATS[j], round(point[m, j], 3), f'[{lo[m, j]:.3f}, {hi[m, j]:.3f}]'] for m, n in enumerate(names) for j in range(len(STATS))]
T = pd.DataFrame(rows, columns=['model', 'statistic', 'estimate', '95% CI (cluster bootstrap)'])
pd.set_option('display.width', 220); print('\n=== Experiment 5a: 3-class statistics with 95% CIs (all 634 proteins) ==='); print(T.to_string(index=False))
T.to_csv('exp5_ci.csv', index=False)

pairs = [('ESM-2, linear classifier', 'SP+length+composition'), ('ESM-2, MCNN', 'SP+length+composition'), ('ESM-2, MCNN', 'ESM-2, linear classifier')]
rows = []
for A_, B_ in pairs:
    ia, ib = names.index(A_), names.index(B_)
    d = draws[:, ia, :] - draws[:, ib, :]; dp = point[ia] - point[ib]
    for j, s in enumerate(STATS):
        l, h = np.percentile(d[:, j], [2.5, 97.5]); rows.append([f'{A_} minus {B_}', s, round(dp[j], 3), f'[{l:.3f}, {h:.3f}]', 'excludes 0' if (l > 0 or h < 0) else 'includes 0'])
D = pd.DataFrame(rows, columns=['difference', 'statistic', 'estimate', '95% CI', 'zero?'])
print('\n=== Experiment 5b: paired differences (same resampled clusters) ==='); print(D.to_string(index=False)); D.to_csv('exp5_differences.csv', index=False)

# ---------------- Experiment 1a: Class B vs Overlap from the 3-class probabilities ----------------
m_ecm = y > 0; ye = (y[m_ecm] == 2).astype(int); ge = grp[m_ecm]
print(f'\nECM-annotated proteins: {m_ecm.sum()} (Class B {int((y == 1).sum())}, Overlap {int((y == 2).sum())})')
def auc_bo(idx):
    out = np.zeros(len(names))
    for m, n in enumerate(names):
        v = []
        for r in range(R):
            o = models[n][r][m_ecm][idx]; s = o[:, 2] / (o[:, 1] + o[:, 2]); v.append(roc_auc_score(ye[idx], s))
        out[m] = np.mean(v)
    return out
p1 = auc_bo(np.arange(m_ecm.sum())); d1 = np.array([auc_bo(i) for i in boot_indices(ge, a.boot, 1)])
l1, h1 = np.percentile(d1, [2.5, 97.5], axis=0)
T1 = pd.DataFrame({'model': names, 'AUC, Overlap vs Class B': p1.round(3), '95% CI': [f'[{l:.3f}, {h:.3f}]' for l, h in zip(l1, h1)]})
print('\n=== Experiment 1a: aging-positive vs aging-negative among ECM-annotated proteins (from the 3-class models) ==='); print(T1.to_string(index=False))
T1.to_csv('exp1a_B_vs_overlap.csv', index=False)

# ---------------- Experiment 1b: dedicated classifiers trained only on Class B + Overlap ----------------
sub = np.where(m_ecm)[0]; feats = {'SP+length+composition': Xs[sub], 'Annotation (UniProt location)': Xa[sub], 'ESM-2, linear classifier': E[sub]}
bin_oof = {n: np.zeros((R, len(sub))) for n in feats}
for r in range(R):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(P.N_SPLITS, shuffle=True, random_state=r).split(np.zeros(len(sub)), ye, ge)):
        for n, X in feats.items(): bin_oof[n][r, te] = P.clf().fit(X[tr], ye[tr]).predict_proba(X[te])[:, 1]
fn = list(feats)
def auc_bin(idx): return np.array([np.mean([roc_auc_score(ye[idx], bin_oof[n][r][idx]) for r in range(R)]) for n in fn])
p2 = auc_bin(np.arange(len(sub))); d2 = np.array([auc_bin(i) for i in boot_indices(ge, a.boot, 2)]); l2, h2 = np.percentile(d2, [2.5, 97.5], axis=0)
T2 = pd.DataFrame({'model': fn, 'AUC, Overlap vs Class B': p2.round(3), '95% CI': [f'[{l:.3f}, {h:.3f}]' for l, h in zip(l2, h2)]})
print('\n=== Experiment 1b: dedicated Class B vs Overlap classifiers (trained on the 136 ECM-annotated proteins only) ==='); print(T2.to_string(index=False))
T2.to_csv('exp1b_B_vs_overlap_dedicated.csv', index=False)
print('\nReading guide: an AUC whose 95% CI includes 0.5 means no detectable aging-specific signal among ECM proteins in this data.')
