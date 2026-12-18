# CytoSim-Lite: Multimodal Drug-Response Prediction on Cancer Cell Lines

A reproducible, end-to-end machine learning pipeline simulating virtual cancer cell responses to drug treatments (`ln_ic50`) from gene expression and molecular structure, benchmarked strictly against linear and tree baselines.

> **Research Prototype Disclaimer:** This project is an educational and data science portfolio prototype inspired by virtual-cell research. It is strictly for research and decision-support exploration and requires wet-lab experimental validation before any clinical application.

## 1. The Problem: The Biopsy Bottleneck
When an oncologist takes a tumor biopsy, laboratories only receive a tiny sample of live cancer cells—often enough to physically test just a handful of drugs before the sample runs out. `CytoSim-Lite` tackles this bottleneck computationally by learning from cancer cell-line gene expression and drug chemical structures to rank thousands of candidate drug–cell pairs *in silico*, allowing real labs to focus scarce physical tissue on the top candidates.

## 2. How It Works (Architecture)
`CytoSim-Lite` uses a multimodal dual-branch architecture that processes biological and chemical data separately before fusing them to predict drug efficacy:

```text
 [1. INPUTS]                  [2. REPRESENTATION LAYERS]         [3. FUSION & OUTPUT]
┌──────────────────┐         ┌──────────────────────────┐       ┌─────────────────────────┐
│ Cancer Cell Line │         │ Biology Branch (MLP)     │       │                         │
│ Gene Expression  ├────────►│ Encodes tumor transcript │──┐    │ Predicted Efficacy      │
│ (GDSC2 matrix)   │         │ profile into embedding   │  ▼    │ Score (ln_ic50)         │
└──────────────────┘         └──────────────────────────┘ ┌───┐ │                         │
                                                          │ F │─► + Comparison vs.        │
┌──────────────────┐         ┌──────────────────────────┐ │ u │ │   Mean / Ridge /        │
│ Drug Structure   │         │ Chemistry Branch (RDKit) │ │ s │ │   XGBoost Baselines     │
│ (SMILES string)  ├────────►│ 2048-bit Morgan          │──┘   └─────────────────────────┘
└──────────────────┘         │ Fingerprint → MLP        │
                             └──────────────────────────┘
```

## 3. Repository Structure
- `notebooks/01_data_prep_and_eda.ipynb` — GDSC2 audit (`92,029` deduplicated pairs, `805` cell lines, `137` drugs), RDKit Morgan fingerprints, and modular EDA.
- `notebooks/02_baselines_vs_linear.ipynb` — Leakage-free **cold-cell** and **cold-drug** splits with **Mean**, **Ridge**, and **XGBoost** baselines.
- `notebooks/03_multimodal_pytorch.ipynb` — Dual-branch PyTorch MLP (`CytoSimNet`) benchmarked on the exact same splits.
- `notebooks/04_error_analysis_and_limitations.ipynb` — Residual diagnostics, feature importance, hardest unseen drugs/cell lines, and domain limitations.
- `requirements.txt` — Python dependencies for reproducibility.

## 4. Methodology (Leakage-Free by Design)
- **Group-aware splits:** `GroupShuffleSplit(test_size=0.2, random_state=42)` holds out entire `cell_line_id` groups (**Cold-Cell**) or `drug_name` groups (**Cold-Drug**).
- **Fold-safe preprocessing:** Gene-variance selection (`top_k=1000`) and `StandardScaler` are fit strictly on training cell lines.

## 5. Results (Cold Splits, `seed=42`)

| Split | Model | RMSE ↓ | Pearson r ↑ | R² ↑ |
| :--- | :--- | :---: | :---: | :---: |
| Cold-Cell | Mean Predictor | 2.7565 | — | -0.0035 |
| Cold-Cell | Ridge (`alpha=100`) | 1.6887 | 0.8011 | 0.6233 |
| Cold-Cell | **XGBoost** | **1.3620** | **0.8713** | **0.7550** |
| Cold-Cell | CytoSimNet (MLP) | 1.3772 | 0.8694 | 0.7495 |
| Cold-Drug | Mean Predictor | 2.2639 | — | -0.1960 |
| Cold-Drug | Ridge (`alpha=100`) | 2.1195 | 0.2932 | -0.0482 |
| Cold-Drug | **XGBoost** | **2.0095** | **0.3552** | **0.0577** |
| Cold-Drug | CytoSimNet (MLP) | 2.0760 | **0.3578** | -0.0056 |

## 6. Key Takeaways & Limitations
- **Asymmetric generalization:** Cold-cell prediction is strong (**XGBoost R² = 0.7550**), whereas cold-drug extrapolation remains tough (**R² = 0.0577**).
- **Honest benchmarking:** `CytoSimNet` beats Ridge and slightly edges XGBoost on Cold-Drug Pearson *r* (`0.3578` vs. `0.3552`), while XGBoost keeps the best RMSE on both splits.
- **Data & chemistry caveats:** Replicate GDSC2 measurements carry a median spread of `0.697` `ln_ic50`, small inorganic complexes (like Cisplatin) are sparsely represented by Morgan fingerprints, and *in vitro* cell lines omit patient-level demographics and pharmacokinetics.

## 7. Future Work
- Replace static Morgan fingerprints with pretrained molecular embeddings (e.g., ChemBERTa or GNNs) to improve Cold-Drug generalization.
- Add early stopping, k-fold group cross-validation, and checkpointing to `CytoSimNet`.
- Deploy a lightweight interactive demo (Streamlit or Gradio) for exploring predictions on existing cell lines and drugs.
