# 🧬 Adaptive Multi-Specialist Ensemble — Thyroid Disease Diagnosis

> 3 specialist LightGBM models with uncertainty-aware adaptive weighting.  
> **100% Recall · 99.47% Accuracy · 99.89% AUROC** on 3,772 patient records.

## Why it's different
Standard ML models treat all features equally. This system mimics real clinical thinking — 
a Hormonal Expert reads lab values, a Clinical Expert reads patient history, and a Generalist 
sees everything. Each specialist is weighted by its *confidence for that specific patient*, not 
fixed equal weights.

## Results
| Model | Accuracy | Recall | AUROC |
|---|---|---|---|
| Logistic Regression | 88.36% | 78.26% | 93.35% |
| Random Forest | 98.94% | 86.96% | 99.89% |
| **Adaptive Ensemble (Ours)** | **99.47%** | **100%** | **99.89%** |

Zero false negatives. Every sick patient detected.

## Stack
`Python` `LightGBM` `SMOTE-NC` `SHAP` `TensorBoard` `scikit-learn`

## Run it
```bash
pip install -r requirements.txt
python main.py --mode full   # full pipeline
python demo.py               # sample predictions
tensorboard --logdir=logs/   # training monitor
```

## Author
[Yuvaraj R](https://www.linkedin.com/in/yuvaraj-r) · B.E. CSE · K. Ramakrishnan College of Engineering****
