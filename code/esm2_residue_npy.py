"""Per-residue ESM-2 (650M, layer 33) embeddings for the MCNN, one fixed-length array for all proteins.
Usage (run from the Fibrosis/fasta folder):
  python ../code/esm2_residue_npy.py -in by_label/labeled_634.fasta -out esm2_res_634            # maxlen 1022 (default)
  python ../code/esm2_residue_npy.py -in by_label/labeled_634.fasta -out esm2_res_634_L2048 --maxlen 2048
Writes  <out>.npy      float16, shape (N, maxlen, 1280); zero-padded; proteins longer than maxlen keep their FIRST maxlen residues
        <out>_acc.txt  accessions, same order as the array (the MCNN scripts align labels by accession, not by row number)
        <out>_len.npy  residues actually used per protein
ESM-2 reads at most 1022 residues per pass. Longer proteins are embedded in overlapping 1022-residue windows (stride 512);
residues covered by two or more windows get the average of their window embeddings, so each residue has one vector.
Design choices to report in Methods: maxlen, truncation to the N-terminus, window stitching.
"""
import argparse, logging, numpy as np
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
WIN, STRIDE = 1022, 512

def read_fasta(path):
    recs, acc, seq = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            if acc is not None: recs.append((acc, ''.join(seq)))
            acc, seq = line[1:].split('|')[0], []
        elif line: seq.append(line)
    if acc is not None: recs.append((acc, ''.join(seq)))
    return recs

def stitch(seq, embed_window, maxlen, win=WIN, stride=STRIDE):
    """Per-residue vectors for the first min(len(seq), maxlen) residues. embed_window(subseq) -> (len(subseq), D)."""
    n = len(seq); need = min(n, maxlen)
    starts = [0] if n <= win else [s for s in range(0, n - win + stride, stride) if s < need]
    tot = cnt = None
    for s in starts:
        w = seq[s:s + win]; h = embed_window(w)
        if tot is None: D = h.shape[1]; tot = np.zeros((n if n <= win else min(n, starts[-1] + win), D), np.float32); cnt = np.zeros(len(tot), np.float32)
        tot[s:s + len(w)] += h; cnt[s:s + len(w)] += 1
    return (tot[:need] / cnt[:need, None])

if __name__ == "__main__":
    import torch, esm
    ap = argparse.ArgumentParser(); ap.add_argument("-in", "--path_input", required=True); ap.add_argument("-out", "--prefix", required=True)
    ap.add_argument("--maxlen", type=int, default=1022); a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D(); model = model.to(dev).eval(); conv = alphabet.get_batch_converter()
    n_sub = [0]
    def embed_window(w):
        clean = ''.join(c if c in alphabet.tok_to_idx else 'X' for c in w.upper()); n_sub[0] += sum(1 for c, d in zip(w.upper(), clean) if c != d)
        _, _, tok = conv([('x', clean)])
        with torch.no_grad():
            rep = model(tok.to(dev), repr_layers=[33], return_contacts=False)["representations"][33][0, 1:len(clean) + 1]
        return rep.float().cpu().numpy()
    recs = read_fasta(a.path_input); logging.info("%d sequences on %s | maxlen %d", len(recs), dev, a.maxlen)
    arr = np.lib.format.open_memmap(a.prefix + '.npy', mode='w+', dtype=np.float16, shape=(len(recs), a.maxlen, 1280)); used = []
    for i, (acc, seq) in enumerate(recs):
        h = stitch(seq, embed_window, a.maxlen); arr[i, :len(h)] = h.astype(np.float16); used.append(len(h))
        if i % 100 == 0: logging.info("%d / %d", i, len(recs))
    arr.flush()
    open(a.prefix + '_acc.txt', 'w').write('\n'.join(r[0] for r in recs)); np.save(a.prefix + '_len.npy', np.array(used))
    logging.info("saved %s.npy shape=%s | residues replaced by X: %d | proteins cut to %d: %d",
                 a.prefix, arr.shape, n_sub[0], a.maxlen, sum(len(r[1]) > a.maxlen for r in recs))
