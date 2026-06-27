# NeuroGATE — Graph Transformer for Gene Regulatory Network Inference

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyG-3C2179?style=flat-square"/>
  <img src="https://img.shields.io/badge/Scanpy-009E73?style=flat-square"/>
  <img src="https://img.shields.io/badge/10x_Genomics_Multiome-0088CC?style=flat-square"/>
  <img src="https://img.shields.io/badge/Self--Supervised-FF6B35?style=flat-square"/>
  <img src="https://img.shields.io/badge/HPC%2FSLURM-555555?style=flat-square"/>
</p>

**NeuroGATE** (Neural Gene Regulatory Attention Transformer Engine) is a self-supervised graph transformer that infers **directed, weighted Gene Regulatory Networks (GRNs)** from 10x Genomics single-cell Multiome data (simultaneous scRNA-seq + scATAC-seq).

Developed during academic research at **UC Irvine Biosciences Division**.  
Applied to the **10x Genomics Alzheimer's Disease Mouse Brain** dataset (~33k cells, ~99k features).

---

## What's Novel

Standard GRN methods (GENIE3, SCENIC) use correlation or regression. NeuroGATE is different:

| Feature | GENIE3 / SCENIC | NeuroGATE |
|---------|----------------|-----------|
| Regulatory prior | None | ATAC chromatin accessibility (biological constraint) |
| Directionality | Symmetric correlations | Directed attention weights α(i→j) |
| Disease context | None | Global conditioning vector injected into attention |
| Training signal | Supervised TF labels | Self-supervised masked node reconstruction |
| Scalability | O(G²) | Sparse KNN graph — O(G·k) |
| Architecture | Tree ensembles / regression | Custom graph transformer (PyTorch + PyG) |

The core architectural contribution is `TFSpecificTransformerConv` — a custom graph attention layer that extends standard multi-head attention with a **bias MLP** that injects ATAC edge evidence and a global disease context vector directly into the attention score:

```
Standard:   α(i→j) = softmax( Q[j]·K[i] / √d )
NeuroGATE:  α(i→j) = softmax( (Q[j]·K[i] / √d  +  BiasNet(edge_attr ∥ disease_ctx)) / T )
```

The learned **α(i→j)** is directly used as the regulatory weight in the output GRN.

---

## Architecture

```
scRNA-seq + scATAC-seq (10x Multiome H5)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│  PREPROCESSING PIPELINE                             │
│                                                     │
│  read_10x_h5()  →  split_rna_atac()                │
│       │                   │                         │
│  RNA (cells × genes)   ATAC (cells × peaks)        │
│       │                   │                         │
│  basic_cell_filter()  (bottom 5% removed)           │
│       │                                             │
│  subset_genes_with_atac()                           │
│    → ATAC-supported top-k HVGs (k=3000–10000)      │
│       │                                             │
│  preprocess_rna_scanpy()                            │
│    → normalize_total + log1p (Scanpy)               │
│       │                                             │
│  build_node_features()                              │
│    → [mean, std, q05, q95] per gene → StandardScaler│
└─────────────────┬───────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────┐
│  ATAC-GUIDED GRAPH CONSTRUCTION                     │
│                                                     │
│  build_peak_to_gene_matrix()  → M (peaks × genes)  │
│  compute_gene_activity()      → GA = ATAC @ M       │
│  tfidf_transform()            → removes depth bias  │
│  build_abs_similarity()       → cosine sim (G × G)  │
│  build_incoming_knn_edges()   → sparse KNN (k=10)   │
│                                                     │
│  Edge features per edge (i→j):                      │
│    [co-accessibility, gene_j var, gene_j mean]      │
└─────────────────┬───────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────┐
│  NeuroGATE MODEL                                    │
│                                                     │
│  Linear Encoder  →  LayerNorm  →  Dropout           │
│         │                                           │
│  TFSpecificTransformerConv                          │
│    Q, K, V projections (multi-head)                 │
│    scores = Q[dst]·K[src] / √d                      │
│    bias   = BiasMLP(edge_attr ∥ disease_ctx)        │
│    α      = softmax((scores + bias) / T)  ← cached  │
│    out    = Σ α · V[src]  (scatter sum)             │
│         │                                           │
│  ReLU  →  LayerNorm  →  Dropout                     │
│         │                                           │
│  Linear Decoder  →  recon (genes × 4)              │
│                                                     │
│  Loss: SmoothL1(recon[masked], x[masked])           │
│  Objective: 15% masked node reconstruction          │
└─────────────────┬───────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────┐
│  GRN EXTRACTION                                     │
│                                                     │
│  extract_grn()                                      │
│    α averaged over heads                            │
│    → DataFrame(source, target, weight)              │
│    → sorted by weight descending                    │
│    → saved: NeuroGATE_GRN_multiome_directed.csv     │
└─────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Graph construction | ATAC TF-IDF cosine KNN (k=10) | Chromatin accessibility constrains regulatory possibility; KNN enforces biological sparsity |
| Node features | [mean, std, q05, q95] per gene | Captures expression distribution, not just mean; 4-dim keeps model small |
| Edge features | [co-accessibility, ga_var, ga_mean] | ATAC signal quality per edge, standardised |
| Attention bias | MLP(edge_attr ∥ disease_context) | Injects biological evidence beyond pure Q·K similarity |
| Temperature | T = 2.0 | Softens attention distribution; prevents degenerate hard routing |
| Training | Masked node reconstruction (15%) | Self-supervised — no regulatory ground truth labels needed |
| Loss | SmoothL1 (β=0.5) | Robust to outlier expression values vs. MSE |
| Optimiser | AdamW (lr=3e-4, wd=1e-2) | L2 regularisation; stable for small model |
| Disease context | [mean_expr, std_expr, mean_GA, mean_sim] | Global 4-dim vector conditioning attention on population statistics |

---

## Dataset

**10x Genomics Multiome Mouse Brain — Alzheimer's Disease Application Note**

| Property | Value |
|----------|-------|
| Organism | *Mus musculus* (mouse) |
| Tissue | Brain (Alzheimer's disease model) |
| Modalities | scRNA-seq + scATAC-seq (same cells simultaneously) |
| Cells | ~33,000 |
| RNA features | ~32,000 genes |
| ATAC features | ~66,000 chromatin accessibility peaks |
| Total features | ~99,200 |

**Download from 10x Genomics:**
- `filtered_feature_bc_matrix.h5` — combined RNA + ATAC count matrix
- `atac_peaks.bed` — peak genomic coordinates
- `atac_peak_annotation.tsv` — peak → gene mapping

---

## Output

The model outputs a ranked GRN edge list saved to CSV:

```
source    target    weight
Trem2     App       0.8341
Apoe      Clu       0.7912
Bin1      Picalm    0.7603
...
```

Visualise in Cytoscape or NetworkX:

```python
import networkx as nx
G = nx.DiGraph()
top_edges = df_grn[df_grn["weight"] > df_grn["weight"].quantile(0.95)]
for _, row in top_edges.iterrows():
    G.add_edge(row["source"], row["target"], weight=row["weight"])
nx.write_graphml(G, "NeuroGATE_top5pct_GRN.graphml")
```

---

## Requirements

```bash
pip install torch torch-geometric torch-scatter
pip install scanpy anndata h5py scipy
pip install numpy pandas scikit-learn
```

> **GPU recommended.** The model auto-detects CUDA → Apple MPS → CPU.

Tested with Python 3.9+, PyTorch ≥ 2.0, PyG ≥ 2.3, Scanpy ≥ 1.9.

---

## Setup & Usage

```bash
git clone https://github.com/utkarsh027/neurogate
cd neurogate
pip install -r requirements.txt
```

**Update data paths in the notebook:**
```python
H5_PATH  = "/path/to/filtered_feature_bc_matrix.h5"
BED_PATH = "/path/to/atac_peaks.bed"
TSV_PATH = "/path/to/atac_peak_annotation.tsv"
```

**Run:**
```bash
jupyter notebook NeuroGATE_GRN_Professional.ipynb
```

For fast prototyping, use `n_genes=3_000`. For full coverage, use `n_genes=10_000`.

---

## Project Structure

```
neurogate/
├── NeuroGATE_GRN_Professional.ipynb   # Full pipeline — 16 sections, all code
├── requirements.txt
└── README.md
```

**Notebook sections:**
1. Setup & Imports
2. Device Detection (CUDA / MPS / CPU)
3. Data Configuration
4. Data Loading & Modality Splitting
5. Peak Annotation Loading
6. Data Pipeline Execution
7. Cell Quality Control
8. ATAC-Supported Gene Selection
9. RNA Normalisation & Node Features
10. Gene Activity Computation
11. ATAC-Guided Graph Construction
12. NeuroGATE Model Architecture
13. Self-Supervised Training
14. Model Diagnostics
15. GRN Extraction & Export
16. Next Steps & Extensions

---

## Limitations & Future Work

- Training uses 10 epochs for prototype — full training: 100–500 epochs with cosine LR decay
- Current graph uses symmetric KNN — future: directed regulation via TF binding motif integration
- Validation against ChIP-seq TF targets and ENCODE regulatory data is planned
- Extension to cell-type-specific GRNs (cluster → per-cluster GRN) ongoing

---

## Citation

```
Tiwari, U. (2024). NeuroGATE: Graph Transformer for Gene Regulatory Network
Inference from Single-Cell Multiome Data. UC Irvine Biosciences Division.
GitHub: https://github.com/utkarsh027/neurogate
```

---

## Author

**Utkarsh Tiwari** — MSc Data Science, UC Irvine  
[github.com/utkarsh027](https://github.com/utkarsh027) · [LinkedIn](https://www.linkedin.com/in/utkarsh-tiwari-330857166/)  
utkarsh.rishitiwari1999@gmail.com
