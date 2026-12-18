# CytoSim-Lite: Multimodal Drug-Response Prediction on Cancer Cell Lines

**A reproducible, end-to-end machine learning pipeline simulating virtual cancer cell responses to drug treatments, benchmarked strictly against linear baselines.**

> **Research Prototype Disclaimer:** *This project is an educational and data science portfolio prototype inspired by virtual-cell research. It is strictly for research and decision-support exploration and requires wet-lab experimental validation before any clinical application.*


## 1. The Problem: The Biopsy Bottleneck
When an oncologist takes a tumor biopsy, laboratories only receive a tiny sample of live cancer cells—often enough to physically test just a handful of drugs before the sample runs out. **CytoSim-Lite** tackles this bottleneck computationally by learning from cancer cell-line gene expression and drug chemical structures to rank thousands of candidate drug–cell pairs *in silico*, allowing real labs to focus scarce physical tissue on the top candidates.

---

## 2. How It Works (Architecture)
CytoSim-Lite uses a **multimodal dual-branch architecture** that processes biological and chemical data separately before fusing them to predict drug efficacy:

```text
 [1. INPUTS]                  [2. REPRESENTATION LAYERS]         [3. FUSION & OUTPUT]
┌──────────────────┐         ┌──────────────────────────┐       ┌─────────────────────────┐
│ Cancer Cell Line │         │ Biology Branch (MLP)     │       │                         │
│ Gene Expression  ├────────►│ Encodes tumor transcript │──┐    │ Predicted Efficacy      │
│ (GDSC2 RNA-seq)  │         │ profile into embedding   │  ▼    │ Score (Normalized IC50) │
└──────────────────┘         └──────────────────────────┘ ┌───┐ │                         │
                                                          │ F │─► + Comparison vs.        │
┌──────────────────┐         ┌──────────────────────────┐ │ u │ │   Ridge / XGBoost       │
│ Drug Structure   │         │ Chemistry Branch (RDKit) │ │ s │ │   Baselines             │
│ (SMILES string)  ├────────►│ 2048-bit Morgan          │──┘   └─────────────────────────┘
└──────────────────┘         │ Fingerprint → MLP        │
                             └──────────────────────────┘
