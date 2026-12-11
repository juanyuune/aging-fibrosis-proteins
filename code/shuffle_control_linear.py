"""Shuffled-label control for the linear models (ESM-2 mean-pooled and the baselines).

Run from the folder that holds pipeline.py, model_ready_dataset_v6.csv and by_label/:
    python shuffle_control_linear.py --features esm2.npz

It re-uses pipeline.py (same data, same CD-HIT groups, same folds, same classifier), and mirrors the
MCNN control: training labels are permuted within each training fold with RandomState(100 + repeat);
test folds keep their true labels. Each feature set is also run with true labels through the same
code path, as a check that it reproduces the reported numbers (ESM-2 three-class MCC 0.493).
"""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument('--features', default=None, help='esm2.npz with arrays X and acc (as used by pipeline.py)')
ap.add_argument('--repeats', type=int, default=P.N_REPEATS)
a = ap.parse_args()

df, lab, y, grp = P.load()
Xs, sp = P.seq_feats(lab)
terms, vocab = P.loc_vocab(lab)
Xa = P.ann_feats(lab, terms, vocab, sp)
sets = {'SP+length+composition': Xs, 'Annotation (UniProt location)': Xa, 'Sequence+annotation': np.hstack([Xs, Xa])}
if a.features:
    z = np.load(a.features, allow_pickle=True)
    E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
    assert not np.isnan(E).any(), 'some labeled proteins have no embedding'
    sets['ESM-2 (mean-pooled)'] = E

folds = P.make_folds(y, grp, range(a.repeats))      # same seeds and procedure as the main analysis
names = ['Class A', 'Class B', 'Overlap']
rows = []
for name, X in sets.items():
    for shuffled in (False, True):
        for s, f in folds.items():
            oof = np.zeros((len(y), 3))
            for k in range(P.N_SPLITS):
                tr, te = f != k, f == k
                ytr = np.random.RandomState(100 + s).permutation(y[tr]) if shuffled else y[tr]
                oof[te] = P.clf().fit(X[tr], ytr).predict_proba(X[te])
            pred = oof.argmax(1)
            aucs = [roc_auc_score(y == c, oof[:, c]) for c in range(3)]
            rows.append([name, 'shuffled' if shuffled else 'true labels', s, matthews_corrcoef(y, pred), np.mean(aucs)] + aucs)

R = pd.DataFrame(rows, columns=['features', 'labels', 'repeat', 'MCC3', 'macroAUC'] + [f'AUC_{n}' for n in names])
R.to_csv('shuffle_control_linear_repeats.csv', index=False)
g = R.groupby(['features', 'labels'], sort=False)[['MCC3', 'macroAUC'] + [f'AUC_{n}' for n in names]]
S = pd.concat({'mean': g.mean(), 'sd': g.std()}, axis=1).round(3)   # sd = sample SD (n - 1), as elsewhere
S.to_csv('shuffle_control_linear_summary.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(S.to_string())
print('repeats:', a.repeats, '| proteins:', len(y), '| clusters:', len(set(grp)))
