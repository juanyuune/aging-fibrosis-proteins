"""Experiment 6: does the ESM-2 advantage depend on shared domains? (exploratory, post hoc)
Keeps the main CD-HIT 40% grouped folds. For every test protein in every repeat, counts the proteins in the
TRAINING folds of that repeat that share at least one retained Pfam domain with it (a domain is retained when
at most --max_domain_size of the 634 labeled proteins carry it). Test proteins are then split into strata by
that count and the models are compared inside each stratum.
Run from Fibrosis/fasta:
    python ../code/exp6_domain_strata.py --features esm2_650M_labeled.npz --pfam ../domains/uniprot_pfam.tsv --out exp6
Strata cut-points (--cuts 1 6 gives: 0 relatives / 1-5 / 6 or more) and the domain size limit are our choices,
made before looking at the result, and are arbitrary. Intervals come from resampling whole CD-HIT clusters.
"""
import os, sys, argparse, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef
sys.path.insert(0, os.getcwd())
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument('--features', required=True); ap.add_argument('--pfam', required=True)
ap.add_argument('--out', default='exp6'); ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--boot', type=int, default=500)
ap.add_argument('--max_domain_size', type=int, default=20)
ap.add_argument('--cuts', type=int, nargs='+', default=[1, 6])
a = ap.parse_args(); R = a.repeats; cuts = np.array(a.cuts); K = len(cuts) + 1
os.makedirs(a.out, exist_ok=True)
warnings.filterwarnings('ignore')

df, lab, y, grp = P.load()
y = np.asarray(y); grp = np.asarray(grp); n = len(y)
print('class counts', np.bincount(y))
assert list(np.bincount(y)) == [498, 98, 38], 'class order differs from A, B, Overlap: check P.load()'
Xs, sp = P.seq_feats(lab); terms, vocab = P.loc_vocab(lab); Xa = P.ann_feats(lab, terms, vocab, sp)
z = np.load(a.features, allow_pickle=True)
E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
assert not np.isnan(E).any()
feats = {'SP+length+composition': Xs, 'Annotation (UniProt location)': Xa, 'ESM-2, linear classifier': E}
BASE, ESM = 'SP+length+composition', 'ESM-2, linear classifier'

# Pfam domains of each labeled protein (same lookup as exp4_family.py)
pf = pd.read_csv(a.pfam, sep='\t'); pf.columns = ['Entry', 'Pfam']
dom = {e: set(str(s).replace(' ', '').split(';')) - {''} for e, s in zip(pf.Entry, pf.Pfam.fillna(''))}
prot_dom = [dom.get(c, dom.get(o, set())) for c, o in zip(lab.uniprot_current, lab.uniprot_accession)]
count = {}
for d in prot_dom:
    for x in d: count[x] = count.get(x, 0) + 1
members = {}
for i, d in enumerate(prot_dom):
    for x in d:
        if count[x] <= a.max_domain_size: members.setdefault(x, []).append(i)
rel = []
for i, d in enumerate(prot_dom):
    s = set()
    for x in d:
        if x in members: s.update(members[x])
    s.discard(i); rel.append(np.array(sorted(s), dtype=int))
print('retained domains:', len(members), '| proteins with at least one retained domain:',
      sum(len(r) > 0 for r in rel), 'of', n)

# main CD-HIT grouped folds (the same call exp4_family.py and the main analysis use)
folds = P.make_folds(y, grp, range(R))
fl = list(folds.values())
for f in fl:
    assert pd.DataFrame({'g': grp, 'f': f}).groupby('g').f.nunique().max() == 1, 'a cluster is split across folds'

# number of training-fold relatives of each test protein, per repeat
nrel = np.zeros((R, n), int); strata = np.zeros((R, n), int)
for r, f in enumerate(fl):
    for i in range(n):
        nrel[r, i] = int((f[rel[i]] != f[i]).sum()) if len(rel[i]) else 0
    strata[r] = np.digitize(nrel[r], cuts)
labels = ['0 relatives'] + [f'{cuts[k-1]}-{cuts[k]-1} relatives' for k in range(1, K - 1)] + [f'{cuts[-1]}+ relatives']


def oof_all(X):
    out = []
    for f in fl:
        o = np.zeros((n, 3))
        for k in range(P.N_SPLITS):
            tr, te = f != k, f == k
            o[te] = P.clf().fit(X[tr], y[tr]).predict_proba(X[te])
        out.append(o)
    return np.array(out)


oofs = {m: oof_all(X) for m, X in feats.items()}
for m, o in oofs.items():
    print(m, 'overall 3-class MCC', round(float(np.mean([matthews_corrcoef(y, p.argmax(1)) for p in o])), 3),
          '| mean AUC A/B/Overlap', np.round([np.mean([roc_auc_score(y == c, p[:, c]) for p in o]) for c in range(3)], 3))
print('(compare with the main analysis: baseline 0.351 / ESM-2 0.493; if they differ, the folds are not the main ones)')

names = ['3-class MCC', 'AUC Class A', 'AUC Class B', 'AUC Overlap']


def stat(o, idx, k):
    yy = y[idx]; res = np.full((R, 4), np.nan)
    for r in range(R):
        m = strata[r][idx] == k
        t = yy[m]
        if len(np.unique(t)) < 2: continue
        p = o[r][idx][m]
        res[r, 0] = matthews_corrcoef(t, p.argmax(1))
        for c in range(3):
            if 0 < (t == c).sum() < len(t): res[r, 1 + c] = roc_auc_score(t == c, p[:, c])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.nanmean(res, axis=0)


# descriptive table: who is in each stratum (mean over repeats)
allidx = np.arange(n); desc = []
for k in range(K):
    msk = [strata[r] == k for r in range(R)]
    desc.append(dict(stratum=labels[k], mean_proteins=np.mean([m.sum() for m in msk]),
                     mean_ClassA=np.mean([(m & (y == 0)).sum() for m in msk]),
                     mean_ClassB=np.mean([(m & (y == 1)).sum() for m in msk]),
                     mean_Overlap=np.mean([(m & (y == 2)).sum() for m in msk]),
                     median_relatives=float(np.median(np.concatenate([nrel[r][m] for r, m in enumerate(msk)])))))
desc = pd.DataFrame(desc); print('\nTest proteins by stratum (mean over repeats)'); print(desc.round(1).to_string(index=False))
desc.to_csv(f'{a.out}/exp6_strata_counts.csv', index=False)

# estimates and paired cluster bootstrap
est = {m: np.array([stat(o, allidx, k) for k in range(K)]) for m, o in oofs.items()}
diff_est = est[ESM] - est[BASE]; contrast_est = diff_est[K - 1] - diff_est[0]
cl = pd.factorize(grp)[0]; cmem = [np.where(cl == c)[0] for c in range(cl.max() + 1)]
rng = np.random.RandomState(0); D = []; C = []
for b in range(a.boot):
    idx = np.concatenate([cmem[c] for c in rng.randint(0, len(cmem), len(cmem))])
    d = np.array([stat(oofs[ESM], idx, k) - stat(oofs[BASE], idx, k) for k in range(K)])
    D.append(d); C.append(d[K - 1] - d[0])
D = np.array(D); C = np.array(C)


def ci(v):
    ok = np.isfinite(v)
    return (np.percentile(v[ok], 2.5), np.percentile(v[ok], 97.5), int(ok.sum())) if ok.sum() >= 20 else (np.nan, np.nan, int(ok.sum()))


rows = []
for m in feats:
    for k in range(K):
        rows.append(dict(model=m, stratum=labels[k], **dict(zip(names, est[m][k]))))
pd.DataFrame(rows).to_csv(f'{a.out}/exp6_strata_estimates.csv', index=False)
drows = []
for k in range(K):
    for j, nm in enumerate(names):
        lo, hi, nd = ci(D[:, k, j])
        drows.append(dict(comparison='ESM-2 minus baseline', stratum=labels[k], statistic=nm, estimate=diff_est[k, j], ci_low=lo, ci_high=hi, boot_draws_defined=nd))
for j, nm in enumerate(names):
    lo, hi, nd = ci(C[:, j])
    drows.append(dict(comparison='ESM-2 minus baseline, difference between top and bottom stratum', stratum=f'{labels[K-1]} minus {labels[0]}',
                      statistic=nm, estimate=contrast_est[j], ci_low=lo, ci_high=hi, boot_draws_defined=nd))
dd = pd.DataFrame(drows); dd.to_csv(f'{a.out}/exp6_strata_differences.csv', index=False)
print('\nPer-stratum estimates')
print(pd.DataFrame(rows).round(3).to_string(index=False))
print('\nESM-2 minus baseline, paired cluster bootstrap (boot draws defined shown; undefined where a class is missing in the stratum)')
print(dd.round(3).to_string(index=False))
print('\nwrote', a.out)
