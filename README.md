<h1 align="center">AdapDTI</h1>
<p align="center">
  <b>Adaptive Uncertainty-Aware Tri-Modal Drug–Target Interaction Prediction</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/PyG-2.4%2B-3c8dbc.svg" alt="PyG">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License">
</p>

---

## Overview

**AdapDTI** is a tri-modal framework for drug–target interaction (DTI) prediction that produces
**both an interaction probability and a calibrated epistemic uncertainty** for every drug–protein
pair. Each entity is encoded from three complementary views, fused with a context-conditioned gate,
and matched through a directional cross-attention block before an evidential (Dirichlet) head makes
the final prediction.

<p align="center">
  <img src="assets/adapdti_architecture.svg" alt="AdapDTI architecture" width="100%">
</p>

## Key Contributions

| # | Module | What it does |
|---|--------|--------------|
| 1 | **Instance-Adaptive Modality Gating** | Computes per-pair fusion weights conditioned on the specific drug–protein pair, rather than fixed global weights. |
| 2 | **Asymmetric Interaction-Aware Cross-Attention** | Separate Drug→Protein (binding-pocket search) and Protein→Drug (pharmacophore recognition) attention with a learnable directional bias. |
| 3 | **Evidential Uncertainty Head** | Predicts Dirichlet parameters, yielding both `P(interaction)` and an epistemic uncertainty estimate. |
| 4 | **Focal Contrastive Loss** | Focuses contrastive learning on hard negatives for imbalanced data. |
| 5 | **Gate Diversity Loss** | Entropy regularizer that prevents the adaptive gate from collapsing onto a single modality. |

### Modality breakdown

| Entity | View 1 | View 2 | View 3 |
|--------|--------|--------|--------|
| **Drug** | Molecular graph (`DrugGIN`) | Morgan fingerprint (`MorganDrugEncoder`) | Relational subgraphs (`RelationalGATv2`) |
| **Protein** | Sequence, multi-scale CNN (`ProteinCNN`) | CNN embedding (`ProteinSeqEncoder`) | Relational subgraphs (`RelationalGATv2`) |

All views pass through projection heads into a shared latent space before fusion.

## Installation

```bash
git clone https://github.com/<your-username>/AdapDTI.git
cd AdapDTI

# (recommended) create a fresh environment
conda create -n adapdti python=3.10 -y
conda activate adapdti

# install dependencies
pip install -r requirements.txt
```

> **PyTorch / PyG:** install the build that matches your CUDA version from
> [pytorch.org](https://pytorch.org/get-started/locally/) and
> [pytorch-geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
> If you hit a CUDA kernel mismatch, the trainer falls back to CPU automatically, or you can set
> `'device': 'cpu'` in `CONFIG`.

## Dataset

The script expects the **DAVIS** benchmark in a 5-fold layout. Place the CSV splits as follows:

```
data/
└── DAVIS_5fold/
    └── fold0/
        ├── train.csv
        ├── valid.csv
        └── test.csv
```

Each CSV must contain the columns:

| Column | Description |
|--------|-------------|
| `SMILES` | Drug SMILES string |
| `Target Sequence` | Protein amino-acid sequence |
| `Label` | Binary interaction label (`0` / `1`) |

To use a different fold, update the `train_path` / `valid_path` / `test_path` entries in `CONFIG`.

## Usage

```bash
python adapdti.py
```

Training prints per-epoch AUROC, AUPRC, F1 and mean uncertainty, saves the best checkpoint to
`checkpoints/best_model.pt`, writes `checkpoints/training_history.csv`, and finally evaluates the
best model on the test split.

### Configuration

All hyperparameters live in the `CONFIG` dictionary at the bottom of `adapdti.py`:

| Key | Default | Meaning |
|-----|---------|---------|
| `epochs` | `100` | Training epochs |
| `batch_size` | `16` | Mini-batch size |
| `lr` | `5e-4` | AdamW learning rate |
| `weight_decay` | `1e-4` | Weight decay |
| `lambda_contrast` | `1e-4` | Focal contrastive loss weight |
| `lambda_gate` | `1e-3` | Gate diversity loss weight |
| `temperature` | `0.1` | Contrastive temperature |
| `focal_gamma` | `2.0` | Focal hard-negative exponent |
| `num_heads` | `8` | Cross-attention heads |

## Outputs

```
checkpoints/
├── best_model.pt          # best model + encoders + config + val metrics
└── training_history.csv    # per-epoch train/val metrics
```

## Results

> Fill in with your own runs. Reproduce by running `python adapdti.py` on each fold.

| Dataset | AUROC | AUPRC | F1 | Accuracy | Mean Uncertainty |
|---------|:-----:|:-----:|:--:|:--------:|:----------------:|
| DAVIS (fold 0) | — | — | — | — | — |

## Project Structure

```
AdapDTI/
├── adapdti.py              # full single-file implementation
├── requirements.txt
├── README.md
├── LICENSE
├── CITATION.cff
├── .gitignore
├── assets/
│   ├── adapdti_architecture.svg
│   └── adapdti_architecture.png
└── data/                   # (not tracked) place DAVIS_5fold here
```

## Citation

If you use this code, please cite:

```bibtex
@software{mondal_adapdti,
  author  = {Mondal, Proloy Kumar},
  title   = {AdapDTI: Adaptive Uncertainty-Aware Tri-Modal Drug-Target Interaction Prediction},
  year    = {2026},
  url     = {https://github.com/<your-username>/AdapDTI}
}
```

## License

Released under the [MIT License](LICENSE).
