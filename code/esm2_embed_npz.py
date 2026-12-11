"""ESM-2 (650M) mean-pooled embeddings for a multi-record FASTA, saved as .npz for pipeline.py.
Uses the same fair-esm model you already use (esm.pretrained.esm2_t33_650M_UR50D, layer 33).
Usage:
  python esm2_embed_npz.py -in by_label/labeled_634.fasta -out esm2_650M_labeled.npz
Header must start with the UniProt accession: >ACCESSION|GENE|GROUP|length
Sequences longer than 1022 residues are cut into overlapping 1022-residue windows (stride 512) and
all residue vectors are averaged (our design choice; report it in Methods).
"""
import argparse, logging, numpy as np, torch, esm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
WIN, STRIDE = 1022, 512

def read_fasta(path):
    recs, acc, seq = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            if acc is not None: recs.append((acc, ''.join(seq)))
            acc, seq = line[1:].split('|')[0], []
        elif line:
            seq.append(line)
    if acc is not None: recs.append((acc, ''.join(seq)))
    return recs

def windows(s):
    if len(s) <= WIN: return [s]
    return [s[i:i+WIN] for i in range(0, len(s) - WIN + STRIDE, STRIDE)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-in", "--path_input", required=True)
    ap.add_argument("-out", "--path_output", required=True)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Loading ESM-2 on %s", dev)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(dev).eval(); conv = alphabet.get_batch_converter()
    recs = read_fasta(a.path_input); logging.info("%d sequences", len(recs))
    accs, X, n_sub = [], [], 0
    with torch.no_grad():
        for i, (acc, seq) in enumerate(recs):
            seq = seq.upper()
            clean = ''.join(c if c in alphabet.tok_to_idx else 'X' for c in seq)
            n_sub += sum(1 for c, d in zip(seq, clean) if c != d)
            tot, n = None, 0
            for w in windows(clean):
                _, _, tok = conv([(acc, w)])
                rep = model(tok.to(dev), repr_layers=[33], return_contacts=False)["representations"][33]
                h = rep[0, 1:len(w)+1].float()          # drop <cls>; keep only real residues
                tot = h.sum(0) if tot is None else tot + h.sum(0); n += h.shape[0]
            X.append((tot / n).cpu().numpy()); accs.append(acc)
            if i % 100 == 0: logging.info("%d / %d", i, len(recs))
    np.savez(a.path_output, acc=np.array(accs), X=np.vstack(X))
    logging.info("saved %s  shape=%s  | residues replaced by X: %d", a.path_output, np.vstack(X).shape, n_sub)
