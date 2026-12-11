"""MCNN (multi-scale convolution design of DeepFam, Seo et al. 2018) in PyTorch, on per-residue ESM-2 embeddings, evaluated on the SAME
cluster-grouped folds as pipeline.py. Use this when TensorFlow in your environment cannot see the GPU.
Run from the Fibrosis/fasta folder:
  python ../code/mcnn_grouped_torch.py --emb esm2_res_634 --repeats 1 --out mcnn_test
  python ../code/mcnn_grouped_torch.py --emb esm2_res_634 --repeats 10 --out mcnn_all
  ... --secreted_only   |   --shuffle_labels
Same rules as mcnn_grouped.py: 3 classes; folds from pipeline.make_folds (checked against folds_5x10.csv); class call = highest
probability, no threshold tuned on test folds; class weights from the training fold only; fixed epochs; seeds set;
metrics Sens, Spec, ACC, MCC, AUC (per class, one-vs-rest, plus a 3-class summary). Hyperparameters were chosen in stages on the same folds used for evaluation, so MCNN results are optimistic (see the manuscript, Methods).
Architecture: for each window size w: Conv(1280 -> filters, kernel w, ReLU) -> max over all positions; concatenate ->
Dropout(0.7) -> Dense(hidden, ReLU) -> Dense(3) with L2 1e-3 on the last layer's weights; Adam lr 1e-3; Glorot-uniform
weights, conv/first-dense bias 0.1 (as in the Keras code).
"""
import os, sys, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.getcwd())
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument('--emb', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--window_sizes', type=int, nargs='+', default=[8, 16])
ap.add_argument('--filters', type=int, default=256); ap.add_argument('--hidden', type=int, default=500)
ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--batch_size', type=int, default=32)
ap.add_argument('--secreted_only', action='store_true'); ap.add_argument('--shuffle_labels', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device', dev)

df, lab, y, grp = P.load()
accs = open(a.emb + '_acc.txt').read().split(); idx = {k: i for i, k in enumerate(accs)}
X = np.load(a.emb + '.npy', mmap_mode='r'); X = np.asarray(X[np.array([idx[k] for k in lab.uniprot_accession])])
NAMES = ['Class A', 'Class B', 'Overlap']; M = ['Sens', 'Spec', 'ACC', 'MCC', 'AUC']
if a.secreted_only:
    keep = (lab.signal_peptide == 'Yes').values; X, y, grp = X[keep], y[keep], grp[keep]
folds = P.make_folds(y, grp, range(a.repeats))
if not a.secreted_only:
    ff = pd.read_csv('folds_5x10.csv').set_index('accession').reindex(lab.uniprot_accession)
    for s in range(a.repeats): assert (ff[f'fold_seed{s}'].values == folds[s]).all(), 'folds differ from folds_5x10.csv'
print('proteins', len(y), '| array', X.shape, '| class counts', np.bincount(y))
Xg = torch.from_numpy(X).to(dev)                       # float16 on the device; each batch is cast to float32
yg = torch.from_numpy(y).long().to(dev); D = X.shape[2]

class MCNN(nn.Module):
    def __init__(s, D, ws, nf, nh):
        super().__init__()
        s.convs = nn.ModuleList([nn.Conv1d(D, nf, w) for w in ws])
        s.fc1 = nn.Linear(nf * len(ws), nh); s.fc2 = nn.Linear(nh, 3); s.drop = nn.Dropout(0.7)
        for m in list(s.convs) + [s.fc1]: nn.init.xavier_uniform_(m.weight); nn.init.constant_(m.bias, 0.1)
        nn.init.xavier_uniform_(s.fc2.weight); nn.init.zeros_(s.fc2.bias)
    def forward(s, x):                                  # x: (B, L, D) -> (B, D, L)
        x = x.transpose(1, 2)
        h = torch.cat([F.relu(c(x)).amax(dim=2) for c in s.convs], dim=1)
        return s.fc2(F.relu(s.fc1(s.drop(h))))

def five(yt, score, call):
    tn, fp, fn, tp = confusion_matrix(yt, call, labels=[False, True]).ravel()
    return [tp/(tp+fn), tn/(tn+fp), (tp+tn)/len(yt), matthews_corrcoef(yt, call), roc_auc_score(yt, score)]

rows = []
for s, f in folds.items():
    oof = np.zeros((len(y), 3))
    for k in range(5):
        tr, te = np.where(f != k)[0], np.where(f == k)[0]
        ytr = np.random.RandomState(100 + s).permutation(y[tr]) if a.shuffle_labels else y[tr]
        cw = torch.tensor(compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=ytr), dtype=torch.float32, device=dev)
        torch.manual_seed(1000 * s + k); rs = np.random.RandomState(1000 * s + k)
        model = MCNN(D, a.window_sizes, a.filters, a.hidden).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)
        trt = torch.from_numpy(tr).to(dev); ytrt = torch.from_numpy(ytr).long().to(dev)
        for ep in range(a.epochs):
            model.train(); perm = rs.permutation(len(tr))
            for i in range(0, len(tr), a.batch_size):
                b = torch.from_numpy(perm[i:i + a.batch_size]).to(dev)
                xb = Xg[trt[b]].float(); yb = ytrt[b]
                loss = (cw[yb] * F.cross_entropy(model(xb), yb, reduction='none')).mean() + 1e-3 * model.fc2.weight.pow(2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); out = []
        with torch.no_grad():
            tet = torch.from_numpy(te).to(dev)
            for i in range(0, len(te), a.batch_size): out.append(F.softmax(model(Xg[tet[i:i + a.batch_size]].float()), 1).cpu().numpy())
        oof[te] = np.vstack(out); print(f'repeat {s} fold {k} done', flush=True)
    np.save(os.path.join(a.out, f'oof_repeat{s}.npy'), oof)
    pred = oof.argmax(1); per = []
    for c in range(3):
        per.append(five(y == c, oof[:, c], pred == c)); rows.append([NAMES[c], s] + per[-1])
    rows.append(['3-class (macro)', s, np.mean([q[0] for q in per]), np.mean([q[1] for q in per]), (pred == y).mean(),
                 matthews_corrcoef(y, pred), np.mean([q[4] for q in per])])
R = pd.DataFrame(rows, columns=['class', 'repeat'] + M)
g = R.groupby('class', sort=False)[M]; T = g.mean().round(3); pd.set_option('display.width', 200)
tag = ('secreted only' if a.secreted_only else 'cluster-grouped') + (', shuffled labels' if a.shuffle_labels else '')
print(f'\nMCNN (ESM-2 per-residue, PyTorch), {tag}, mean over {a.repeats} repeats'); print(T.to_string())
T.to_csv(os.path.join(a.out, 'mcnn_metrics.csv')); g.std().round(3).to_csv(os.path.join(a.out, 'mcnn_metrics_sd.csv'))
