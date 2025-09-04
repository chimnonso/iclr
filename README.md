# 🧠 Robust Multimodal Federated Learning for Medical Imaging  
**Byzantine-Resilient ViT-BERT Aggregation with Privacy and Blockchain Auditability**

---

## 📌 Overview

This repository implements a robust, privacy-preserving federated learning framework for medical image analysis using multimodal data. Each client (hospital) trains a local model on paired **dermatology images** and **synthetic clinical dialogues**, using a **Vision Transformer (ViT)** for images and **ClinicalBERT** for text. The system defends against Byzantine clients, preserves privacy via homomorphic encryption, and logs model updates on a simulated blockchain for auditability.

---

## 🚀 Key Features

- **Multimodal Fusion**: Combines ViT and ClinicalBERT via late fusion for diagnosis prediction  
- **Byzantine Resilience**: Robust aggregation using Krum, Bulyan, and Trimmed Mean  
- **Privacy-Preserving**: Homomorphic encryption of model updates  
- **Blockchain Logging**: Tamper-resistant audit trail of global model evolution  
- **Semantically Aligned Data**: Synthetic clinical notes generated from HAM10000 metadata using medical templates

---

## 🧪 Dataset

- **Images**: [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)  
- **Text**: Synthetic clinical dialogues based on [NoteChat](https://arxiv.org/abs/2310.15959) methodology  
- **Metadata**: `HAM10000_metadata.csv` used to generate realistic image–text–label triplets

---

---
## 📁 Folder Structure

fedmultimodal-robust/ ├── models/              # ViT, BERT, Fusion architectures ├── clients/             # Local training + Byzantine attack simulation ├── server/              # Aggregation + blockchain logging ├── data/                # HAM10000 images + synthetic notes + pairing script ├── experiments/         # Training loop + result simulation ├── plots/               # Accuracy, modality ablation, attention maps ├── paper/               # Figures and LaTeX-ready results ├── config.yaml          # Experiment settings └── README.m


## ⚙️ Setup

```bash
conda create -n fedvit_iclr python=3.10
conda activate fedvit_iclr
pip install -r requirements.txt

# Generate semantically aligned multimodal dataset
python data/generate_semantic_pairings.py

# Run federated training
python experiments/run_experiment.py

# Evaluate and plot results
python experiments/simulate_results.py
