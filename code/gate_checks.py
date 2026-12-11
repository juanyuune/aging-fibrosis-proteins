"""Two checks that decide whether the ESM-2 result can be trusted. Same metrics as before: Sens, Spec, ACC, MCC, AUC.
Run from the folder that holds pipeline.py:
    python gate_checks.py --features esm2_650M_labeled.npz

1) transfer: cross-source transfer (Class A vs Class B; positive class = Class B).
   Train on curated-only Class A (CellAge/GenAge) + half of Class B; test on expression-derived-only Class A
   (signatures/SenMayo) + the other half of Class B. Then the reverse. The 61 Class A proteins with both kinds of
   evidence are left out. Class B is split by CD-HIT cluster, and any training protein that shares a cluster with a
   test protein is dropped. 10 random splits. Class call = probability > 0.5; no threshold is tuned.
2) prune: in each test fold, remove the p% of training proteins most similar (ESM-2 cosine) to any test protein, then
   refit. A 'random' arm removes the same number at random, to separate "less data" from "lost near neighbors".
Settings (10 splits, prune levels 10/25/50%) are proposals, fixed before looking at results.
"""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
import pipeline as P

ap = argparse.ArgumentParser(); ap.add_argument('--features', required=True); a = ap.parse_args()
df, lab, y, grp = P.load()
Xs, sp = P.seq_feats(lab); terms, vocab = P.loc_vocab(lab); Xa = P.ann_feats(lab, terms, vocab, sp)
z = np.load(a.features, allow_pickle=True)
E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
assert not np.isnan(E).any(), 'missing embeddings for some labeled proteins'
sets = {'SP+length+composition': Xs, 'Annotation (UniProt location)': Xa, 'ESM-2 (mean-pooled)': E}
yes = lambda c: lab[c].astype(int).values == 1
cur = yes('genage_human') | yes('cellage_any'); exp = yes('sig_any') | yes('senmayo')
M = ['Sens', 'Spec', 'ACC', 'MCC', 'AUC']
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)

def five(yt, score, call):
    """Sens, Spec, ACC, MCC, AUC for one binary question."""
    tn, fp, fn, tp = confusion_matrix(yt, call, labels=[False, True]).ravel()
    return [tp/(tp+fn), tn/(tn+fp), (tp+tn)/len(yt), matthews_corrcoef(yt, call), roc_auc_score(yt, score)]

# ---------------- 1) cross-source transfer ----------------
isA, isB = y == 0, y == 1
srcs = {'curated': isA & cur & ~exp, 'expression': isA & exp & ~cur}
print('Class A curated-only', srcs['curated'].sum(), '| expression-only', srcs['expression'].sum(),
      '| both (excluded)', (isA & cur & exp).sum(), '| Class B', isB.sum())
rows = []
for tr_src, te_src in [('curated', 'expression'), ('expression', 'curated')]:
    for rep in range(10):
        rs = np.random.RandomState(rep)
        cB = np.unique(grp[isB]); rs.shuffle(cB); half = list(cB[:len(cB)//2])
        tr = srcs[tr_src] | (isB & np.isin(grp, half)); te = srcs[te_src] | (isB & ~np.isin(grp, half))
        tr &= ~np.isin(grp, np.unique(grp[te]))              # no shared clusters across the split
        yt = (y[te] == 1); ytr = (y[tr] == 1).astype(int)
        for name, X in sets.items():
            for shuf in (False, True):
                yy = np.random.RandomState(500 + rep).permutation(ytr) if shuf else ytr
                p = P.clf().fit(X[tr], yy).predict_proba(X[te])[:, 1]
                rows.append([f'Train {tr_src}, test {te_src}', name + (' (shuffled labels)' if shuf else ''), rep]
                            + five(yt, p, p > 0.5) + [tr.sum(), te.sum()])
R = pd.DataFrame(rows, columns=['transfer', 'features', 'rep'] + M + ['n_train', 'n_test'])
g = R.groupby(['transfer', 'features'], sort=False)
T1 = g[M].mean().round(3); T1['n_train'] = g.n_train.mean().round(0); T1['n_test'] = g.n_test.mean().round(0)
print('\n=== Cross-source transfer, Class B vs Class A (mean over 10 splits) ==='); print(T1.to_string())
T1.to_csv('gate3_transfer.csv'); g[M].std().round(3).to_csv('gate3_transfer_sd.csv')

# ---------------- 2) nearest-neighbor pruning ----------------
En = E / np.linalg.norm(E, axis=1, keepdims=True)
folds = P.make_folds(y, grp, range(P.N_REPEATS)); rows = []; NAMES = ['Class A', 'Class B', 'Overlap']
use = {k: sets[k] for k in ('SP+length+composition', 'ESM-2 (mean-pooled)')}
for p, mode in [(0, 'none'), (10, 'most similar'), (25, 'most similar'), (50, 'most similar'),
                (10, 'random'), (25, 'random'), (50, 'random')]:
    label = f'{p}% {mode}' if p else 'none'
    for s, f in folds.items():
        oof = {n: np.zeros((len(y), 3)) for n in use}; kept = []
        for k in range(P.N_SPLITS):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
            ms = (En[tr] @ En[te].T).max(1)                  # each training protein's closest test protein
            if mode == 'most similar': keep = tr[ms <= np.percentile(ms, 100 - p)]
            elif mode == 'random': keep = np.random.RandomState(1000 * s + k).choice(tr, int(round(len(tr) * (1 - p / 100))), replace=False)
            else: keep = tr
            kept.append(len(keep))
            for n, X in use.items():
                oof[n][te] = P.clf().fit(X[keep], y[keep]).predict_proba(X[te])
        for n in use:
            pred = oof[n].argmax(1); per = []
            for c in range(3):
                per.append(five(y == c, oof[n][:, c], pred == c)); rows.append([label, n, NAMES[c], s] + per[-1] + [np.mean(kept)])
            rows.append([label, n, '3-class (macro)', s, np.mean([q[0] for q in per]), np.mean([q[1] for q in per]),
                         (pred == y).mean(), matthews_corrcoef(y, pred), np.mean([q[4] for q in per]), np.mean(kept)])
Q = pd.DataFrame(rows, columns=['removed', 'features', 'class', 'rep'] + M + ['n_train'])
g = Q.groupby(['removed', 'features', 'class'], sort=False)
T2 = g[M].mean().round(3); T2['n_train'] = g.n_train.mean().round(0)
T2.to_csv('homology_pruning.csv'); g[M].std().round(3).to_csv('homology_pruning_sd.csv')
show = T2[T2.index.get_level_values('class').isin(['Class B', '3-class (macro)'])]
print('\n=== Training set pruned by similarity to the test fold (all 634 proteins, cluster-grouped folds) ===')
print('Compare "most similar" with "random": the gap is the part due to near neighbors, not to less data.')
print('(Class B and 3-class rows shown; all classes are in homology_pruning.csv)'); print(show.to_string())
