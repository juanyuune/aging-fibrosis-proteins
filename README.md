# Separating aging evidence from ECM annotation in the plasma proteome

Code for the study "Separating aging evidence from extracellular matrix annotation in the plasma proteome with sequence models under identity-grouped cross-validation".

This is an evaluation study, not a predictor. It asks whether protein sequence (ESM-2 embeddings, in a linear classifier and a multi-scale convolutional network) separates proteins with aging evidence only, ECM annotation only, or both, better than signal peptide, UniProt location, length and amino acid composition, when CD-HIT 40% clusters are kept together in cross-validation. Proteins with neither label (Unlabeled) are never used as negatives and are not scored. No ranking is published.

## Status of this repository

This is a first snapshot of the analysis scripts. It does **not** yet contain:

- the label-building scripts, and the code for the random-pathway control and the MCNN sweeps;
- the dataset (`model_ready_dataset_v6.csv`, the CD-HIT cluster file, the Pfam table `domains/uniprot_pfam.tsv` and the saved folds); these will be added once their redistribution terms are confirmed;
- a licence.

The scripts have not been re-run from a clean checkout of this repository.

## Scripts (`code/`)

Run from the folder that holds the dataset (the scripts read `model_ready_dataset_v6.csv` and `by_label/labeled_cdhit40%.clstr` by relative path). The `../code/` paths in the script headers assume a sibling `fasta/` working folder.

| Script | Purpose |
|---|---|
| `esm2_embed_npz.py` | ESM-2 650M mean-pooled embeddings (layer 33; windows of 1,022 residues, stride 512, for longer proteins) |
| `esm2_residue_npy.py` | Per-residue ESM-2 embeddings for the convolutional network |
| `pipeline.py` | Baselines, grouped folds, linear models, metrics, secreted-only analysis |
| `shuffle_control_linear.py` | Shuffled-label control for the linear models |
| `mcnn_grouped_torch.py` | Multi-scale convolutional network (PyTorch) on the same folds |
| `gate_checks.py` | Cross-source transfer and similarity pruning |
| `exp1_exp5.py` | Class B against Overlap, and cluster-bootstrap confidence intervals with paired differences |
| `exp4_family.py`, `exp6_domain_strata.py` | Domain-grouped evaluation and domain strata (exploratory) |

## Clustering

CD-HIT 4.8.1 at 40% sequence identity on the 634 labeled proteins, run as `cd-hit -c 0.4 -n 2 -g 1 -d 0`. This reproduces the saved cluster file exactly (571 clusters); the default mode (`-g 0`) does not.

## Environment

Python 3.11.15, scikit-learn 1.9.0, PyTorch 2.13.0 (CUDA 13.0 build), NumPy 2.0.2, pandas 2.3.3, SciPy 1.17.1.

## Caveats

- MCNN settings were chosen in stages on the same folds used for evaluation, so MCNN results are optimistic.
- Only one language model (ESM-2, 650M parameters) was evaluated.
