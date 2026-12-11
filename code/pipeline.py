"""Aging-vs-ECM three-class experiment: baselines, controls, external check.
Edit the CONFIG block, then run:  python pipeline.py baselines
                                  python pipeline.py external --features esm2.npz
Everything below uses settings PROPOSED in our discussion (5 folds, 10 repeats, C=0.1); none are confirmed standards.
"""
import re, sys, argparse, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import mannwhitneyu

# ---------------- CONFIG ----------------
DATA = 'model_ready_dataset_v6.csv'          # 2,929 proteins + sequences + labels
CLSTR = 'by_label/labeled_cdhit40%.clstr'     # CD-HIT 40% on the 634 labeled proteins
EXT = 'external_validation_table.csv'        # Zhou IPF, Argentieri clock, trial responders/clock
N_SPLITS, N_REPEATS, C = 5, 10, 0.1
OPTIONAL_ANNOTATION = None                   # e.g. 'go_interpro_binary.csv' (acc + 0/1 columns); not provided here
# ----------------------------------------
AA = 'ACDEFGHIKLMNPQRSTVWY'; CLS = {'Class A': 0, 'Class B': 1, 'Overlap': 2}

def load():
    df = pd.read_csv(DATA, keep_default_na=False)
    lab = df[df.group.isin(CLS)].reset_index(drop=True)
    y = lab.group.map(CLS).values
    # cluster ids from CD-HIT .clstr (headers look like >ACCESSION|A...)
    cl, cur = {}, None
    for l in open(CLSTR):
        if l.startswith('>Cluster'): cur = int(l.split()[1]); continue
        m = re.search(r'>([^|]+)\|', l); cl[m.group(1)] = cur
    grp = lab.uniprot_accession.map(cl).values
    assert not pd.isna(grp).any(), 'some labeled proteins missing from the .clstr'
    return df, lab, y, grp.astype(int)

def seq_feats(d):
    comp = np.array([[s.upper().count(a)/max(len(s),1) for a in AA] for s in d.sequence])
    L = np.log(d.length_aa.astype(float).values)[:, None]
    sp = (d.signal_peptide == 'Yes').astype(float).values[:, None]
    return np.hstack([comp, L, sp]), sp

def loc_vocab(d, min_df=10):
    """UniProt 'Subcellular location [CC]' terms. Vocabulary is fixed on the labeled set."""
    def terms(t):
        t = re.sub(r'\{[^}]*\}', '', t.replace('SUBCELLULAR LOCATION:', '')).lower()
        return [x.strip() for x in re.split(r'[.;,]', t) if x.strip()]
    T = d.subcellular_location.apply(terms)
    cnt = pd.Series([x for t in T for x in set(t)]).value_counts()
    return terms, list(cnt[cnt >= min_df].index)

def ann_feats(d, terms, vocab, sp):
    T = d.subcellular_location.apply(terms)
    return np.hstack([np.array([[int(v in set(t)) for v in vocab] for t in T], float), sp])

def make_folds(y, grp, seeds):
    """Return {seed: fold-index array}. Save and reuse the SAME folds for every model, including the MCNN."""
    out = {}
    for s in seeds:
        f = np.full(len(y), -1)
        for k, (_, te) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=s).split(np.zeros(len(y)), y, grp)):
            f[te] = k
        out[s] = f
    return out

def clf(): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight='balanced'))

def cv_scores(X, y, folds, shuffle=False):
    rows = []; oof_all = []
    for s, f in folds.items():
        yy = np.random.RandomState(100+s).permutation(y) if shuffle else y
        oof = np.zeros((len(y), 3))
        for k in range(N_SPLITS):
            tr, te = f != k, f == k
            oof[te] = clf().fit(X[tr], yy[tr]).predict_proba(X[te])
        rows.append([average_precision_score(y == c, oof[:, c]) for c in range(3)] + [roc_auc_score(y == c, oof[:, c]) for c in range(3)])
        oof_all.append(oof)
    r = np.array(rows)
    return r.mean(0), r.std(0), np.mean(oof_all, 0)

def table(rows):
    return pd.DataFrame(rows, columns=['features', 'setting', 'AUPRC_A', 'AUPRC_B', 'AUPRC_O', 'AUROC_A', 'AUROC_B', 'AUROC_O'])

def metrics_table(sets, y, folds, setting):
    """Sensitivity, specificity, ACC, MCC, AUC per class (one-vs-rest) plus a 3-class summary.
    Hard calls = highest predicted probability. No threshold is tuned on test folds."""
    names = ['Class A', 'Class B', 'Overlap']; rows = []
    for name, X in sets.items():
        for s, f in folds.items():
            oof = np.zeros((len(y), 3))
            for k in range(N_SPLITS):
                tr, te = f != k, f == k
                oof[te] = clf().fit(X[tr], y[tr]).predict_proba(X[te])
            pred = oof.argmax(1); per = []
            for c in range(3):
                yt, yp = (y == c), (pred == c)
                tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[False, True]).ravel()
                per.append([tp/(tp+fn), tn/(tn+fp), (tp+tn)/len(y), matthews_corrcoef(yt, yp), roc_auc_score(yt, oof[:, c])])
                rows.append([name, setting, names[c], s] + per[-1])
            rows.append([name, setting, '3-class (macro)', s, np.mean([p[0] for p in per]), np.mean([p[1] for p in per]),
                         (pred == y).mean(), matthews_corrcoef(y, pred), np.mean([p[4] for p in per])])
    R = pd.DataFrame(rows, columns=['features', 'setting', 'class', 'repeat', 'Sens', 'Spec', 'ACC', 'MCC', 'AUC'])
    g = R.groupby(['features', 'setting', 'class'], sort=False)[['Sens', 'Spec', 'ACC', 'MCC', 'AUC']]
    return g.mean().round(3), g.std().round(3)

def baselines(args):
    df, lab, y, grp = load()
    Xs, sp = seq_feats(lab); terms, vocab = loc_vocab(lab); Xa = ann_feats(lab, terms, vocab, sp)
    sets = {'SP flag only': sp, 'Annotation (UniProt location)': Xa, 'SP+length+composition': Xs, 'Sequence+annotation': np.hstack([Xs, Xa])}
    if OPTIONAL_ANNOTATION:
        g = pd.read_csv(OPTIONAL_ANNOTATION, index_col=0).reindex(lab.uniprot_accession).fillna(0).values
        sets['Annotation + GO/InterPro'] = np.hstack([Xa, g]); sets['Sequence + annotation + GO/InterPro'] = np.hstack([Xs, Xa, g])
    if args.features:
        z = np.load(args.features, allow_pickle=True); E = pd.DataFrame(z['X'], index=z['acc']).reindex(lab.uniprot_accession).values
        sets['ESM-2 (mean-pooled)'] = E; sets['ESM-2 + SP+length'] = np.hstack([E, np.log(lab.length_aa.astype(float).values)[:, None], sp])
    folds = make_folds(y, grp, range(N_REPEATS))
    pd.DataFrame({'accession': lab.uniprot_accession, 'group': lab.group, 'cluster': grp, **{f'fold_seed{s}': f for s, f in folds.items()}}).to_csv('folds_5x10.csv', index=False)
    print('clusters', len(set(grp)), '| folds saved to folds_5x10.csv (give this to the MCNN code)')
    rows = []
    for name, X in sets.items():
        m, s, _ = cv_scores(X, y, folds); rows.append([name, 'cluster-grouped'] + list(np.round(m, 3)))
        m, s, _ = cv_scores(X, y, {k: v for k, v in list(folds.items())[:5]}, shuffle=True); rows.append([name, 'grouped, shuffled labels'] + list(np.round(m, 3)))
    # secreted-only
    spm = sp[:, 0] == 1
    yS, gS = y[spm], grp[spm]; fS = make_folds(yS, gS, range(N_REPEATS))
    for name, X in sets.items():
        m, s, _ = cv_scores(X[spm], yS, fS); rows.append([name, 'secreted only'] + list(np.round(m, 3)))
    table(rows).to_csv('baseline_results.csv', index=False)      # AUPRC/AUROC kept in this file only
    pd.set_option('display.width', 250)
    m1, s1 = metrics_table(sets, y, folds, 'cluster-grouped')
    m2, s2 = metrics_table({k: v[spm] for k, v in sets.items()}, yS, fS, 'secreted only')
    M, SD = pd.concat([m1, m2]), pd.concat([s1, s2])
    print(M.to_string())
    M.to_csv('metrics_table.csv'); SD.to_csv('metrics_table_sd.csv')
    print('classes: share all', np.round(np.bincount(y)/len(y), 3), '| secreted only', np.round(np.bincount(yS)/len(yS), 3))
    print('saved: metrics_table.csv (means), metrics_table_sd.csv (SD over 10 repeats), baseline_results.csv (AUPRC/AUROC)')

def external(args):
    """Train on all 634 labeled proteins, score every other protein, compare with measured data.
    Only run this if baselines/ESM-2 passed the decision rule."""
    df, lab, y, grp = load()
    ext = pd.read_csv(EXT, keep_default_na=False).set_index('uniprot_accession')
    z = np.load(args.features, allow_pickle=True); E = pd.DataFrame(z['X'], index=z['acc'])
    Xl = E.reindex(lab.uniprot_accession).values
    unl = df[~df.group.isin(CLS)]
    Xu = E.reindex(unl.uniprot_accession).values
    m = clf().fit(Xl, y); P = m.predict_proba(Xu)
    sc = pd.DataFrame(P, columns=['p_aging_only', 'p_ecm_only', 'p_overlap'], index=unl.uniprot_accession).join(ext)
    sc['p_ecm_any'] = sc.p_ecm_only + sc.p_overlap
    sc.to_csv('unlabeled_scores.csv')
    print('Unlabeled proteins scored:', len(sc))
    for tgt in ['zhou_ipf_FDR_lt_0.05', 'trial_responder_adjP_lt_0.10', 'argentieri_clock_204']:
        s = sc[sc.trial_tested == 1] if 'trial' in tgt else sc
        t = s[tgt].astype(int)
        for col in ['p_aging_only', 'p_ecm_only', 'p_overlap', 'p_ecm_any']:
            print(f'{tgt:32s} {col:14s} AUROC={roc_auc_score(t, s[col]):.3f}  (n={len(s)}, positives={t.sum()})')
    print('Compare each AUROC with the same table from an annotation-only or SP-only score; the model only adds value if it is better.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['baselines', 'external']); p.add_argument('--features', default=None)
    a = p.parse_args(); {'baselines': baselines, 'external': external}[a.mode](a)
