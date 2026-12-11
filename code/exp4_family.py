"""Experiment 4: domain-grouped cross-validation (does the sequence advantage survive when proteins that share a domain stay together?).
Run from Fibrosis/fasta:
    python ../code/exp4_family.py --features esm2_650M_labeled.npz --pfam ../domains/uniprot_pfam.tsv --out exp4
Groups = connected components of (same CD-HIT 40% cluster) OR (share a Pfam domain present in at most N of the 634 labeled proteins).
N = 20 is the main setting (set by us before the run, arbitrary); 10 and 40 are sensitivity checks; N = 0 is the cluster-only reference.
Models: SP+length+composition, UniProt location, ESM-2 linear (same pipeline as exp1_exp5.py). The MCNN is not included.
"""
import os, sys, argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, matthews_corrcoef
sys.path.insert(0, os.getcwd())
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument('--features', required=True); ap.add_argument('--pfam', required=True)
ap.add_argument('--out', default='exp4'); ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--boot', type=int, default=500)
ap.add_argument('--max_domain_sizes', type=int, nargs='+', default=[0, 20, 10, 40])
a = ap.parse_args(); R = a.repeats
os.makedirs(a.out, exist_ok=True)

df, lab, y, grp = P.load()
y = np.asarray(y)
print('class counts', np.bincount(y))
assert list(np.bincount(y)) == [498, 98, 38], 'class order differs from A, B, Overlap: check P.load()'
Xs, sp = P.seq_feats(lab); terms, vocab = P.loc_vocab(lab); Xa = P.ann_feats(lab, terms, vocab, sp)
z = np.load(a.features, allow_pickle=True)
E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
assert not np.isnan(E).any()
feats = {'SP+length+composition': Xs, 'Annotation (UniProt location)': Xa, 'ESM-2, linear classifier': E}

pf = pd.read_csv(a.pfam, sep='\t'); pf.columns = ['Entry', 'Pfam']
dom = {e: set(str(s).replace(' ', '').split(';')) - {''} for e, s in zip(pf.Entry, pf.Pfam.fillna(''))}
prot_dom = [dom.get(c, dom.get(o, set())) for c, o in zip(lab.uniprot_current, lab.uniprot_accession)]
print('proteins with at least one Pfam domain:', sum(len(d) > 0 for d in prot_dom), 'of', len(prot_dom))


def components(grp, prot_dom, max_size):
    n = len(grp); parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj: parent[rj] = ri

    first = {}
    for i, g in enumerate(grp):
        if g in first: union(i, first[g])
        else: first[g] = i
    if max_size > 0:
        count = {}
        for d in prot_dom:
            for x in d: count[x] = count.get(x, 0) + 1
        members = {}
        for i, d in enumerate(prot_dom):
            for x in d:
                if count[x] <= max_size: members.setdefault(x, []).append(i)
        for x, idx in members.items():
            for j in idx[1:]: union(idx[0], j)
    return pd.factorize(np.array([find(i) for i in range(n)]))[0]


def oof_all(X, folds):
    out = []
    for s, f in folds.items():
        o = np.zeros((len(y), 3))
        for k in range(P.N_SPLITS):
            tr, te = f != k, f == k
            o[te] = P.clf().fit(X[tr], y[tr]).predict_proba(X[te])
        out.append(o)
    return np.array(out)


def stat_set(oofs, idx):
    yy = y[idx]; mccs = []; auc = np.zeros((len(oofs), 3))
    for r, o in enumerate(oofs):
        p = o[idx]; mccs.append(matthews_corrcoef(yy, p.argmax(1)))
        for c in range(3): auc[r, c] = roc_auc_score(yy == c, p[:, c])
    return np.concatenate([[np.mean(mccs)], auc.mean(0), [auc.mean()]])   # MCC, AUC A, AUC B, AUC Overlap, macro AUC


stat_names = ['3-class MCC', 'AUC Class A', 'AUC Class B', 'AUC Overlap', 'AUC macro']
rows = []; rng = np.random.RandomState(0)
diff_name = 'ESM-2 linear minus SP+length+composition'
for T in a.max_domain_sizes:
    g = components(np.asarray(grp), prot_dom, T)
    sizes = np.bincount(g)
    info = dict(max_domain_size=T, n_groups=len(sizes), largest_group=int(sizes.max()))
    print(f'\n=== max domain size {T}: {len(sizes)} groups, largest {sizes.max()}, proteins in multi-member groups {int(sizes[sizes > 1].sum())}')
    folds = P.make_folds(y, g, range(R))
    for s, f in folds.items():
        assert pd.DataFrame({'g': g, 'f': f}).groupby('g').f.nunique().max() == 1, 'a group is split across folds'
    oofs = {n: oof_all(X, folds) for n, X in feats.items()}
    allidx = np.arange(len(y))
    for n, o in oofs.items():
        st = stat_set(o, allidx)
        rows.append(dict(**info, model=n, statistic='estimate', **dict(zip(stat_names, st))))
        print(n, np.round(st, 3))
    # paired bootstrap over groups: ESM-2 linear minus SP+length+composition
    members = [np.where(g == k)[0] for k in range(len(sizes))]
    diffs = []
    for b in range(a.boot):
        pick = rng.randint(0, len(members), len(members))
        idx = np.concatenate([members[k] for k in pick])
        try:
            diffs.append(stat_set(oofs['ESM-2, linear classifier'], idx) - stat_set(oofs['SP+length+composition'], idx))
        except ValueError:
            continue
    diffs = np.array(diffs)
    est = stat_set(oofs['ESM-2, linear classifier'], allidx) - stat_set(oofs['SP+length+composition'], allidx)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    for lbl, v in [('estimate', est), ('95% CI low', lo), ('95% CI high', hi)]:
        rows.append(dict(**info, model=diff_name, statistic=lbl, **dict(zip(stat_names, v))))
    print('paired difference (ESM-2 linear minus baseline), bootstrap draws used:', len(diffs))
    print(pd.DataFrame({'estimate': est, 'low': lo, 'high': hi}, index=stat_names).round(3).to_string())
    pd.DataFrame({'accession': lab.uniprot_accession.values, 'group': g}).to_csv(f'{a.out}/groups_N{T}.csv', index=False)
pd.DataFrame(rows).to_csv(f'{a.out}/exp4_summary.csv', index=False)
print('\nwrote', f'{a.out}/exp4_summary.csv')
