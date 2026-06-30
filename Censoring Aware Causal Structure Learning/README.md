# 1. Overview

This project develops a **censoring-aware causal structure learning framework** for longitudinal data subject to **informative censoring**.

Standard causal structure learning methods assume missingness or censoring occurs at random. However, in many real-world longitudinal settings, censoring is **informative**, leading to biased structure estimation.

To address this, we propose an approach that integrates **Inverse Probability of Censoring Weighting (IPCW)** into **Dynamic Bayesian Network (DBN) structure learning**, enabling more robust and unbiased causal discovery.

## Key Contributions

- Integration of IPCW into score-based structure learning
- Development of a censoring-aware Dynamic Bayesian Network (IPCW-DBN)
- Reduction of bias under informative censoring
- Improved stability of learned causal structures
- Empirical validation on synthetic longitudinal data

---

# 2. Methodology

## 2.1 Problem Setting

Let \( X_{1:T} \) denote longitudinal variables and \( C_{1:T} \) denote censoring indicators.

The objective is to learn a causal graph structure \( G \) from incomplete longitudinal observations under censoring.

---

## 2.2 Inverse Probability of Censoring Weighting (IPCW)

To adjust for censoring bias, each observation is assigned a weight:

\[
w_i = \frac{1}{P(C_i = 0 \mid X_i)}
\]

These weights reweight the likelihood contribution of each observation in the structure learning process.

---

## 2.3 Censoring-Aware Structure Learning

We modify the standard DBN score function as follows:

- Weighted log-likelihood using IPCW
- Structural complexity penalty (e.g., BIC-type penalty)

The resulting objective becomes:

> **IPCW-weighted score maximization for DBN structure learning**

This ensures that censored observations are appropriately accounted for during graph estimation.

---

# 3. Repository Structure

Censoring-Aware-Causal-Structure-Learning/
│
├── data/ # Simulated and processed datasets
├── src/
│ ├── ipcw.R / ipcw.py # IPCW estimation
│ ├── dbn.R / dbn.py # Dynamic Bayesian Network model
│ ├── score.R / score.py # IPCW-adjusted score function
│ └── utils.R / utils.py # Utility functions
│
├── experiments/
│ ├── simulation_study.R / .py
│ ├── real_data_analysis.R / .py
│
├── results/
│ ├── figures/
│ └── tables/
│
└── README.Rmd



---

# 4. Experimental Design

## 4.1 Data Settings

We evaluate the proposed method on synthetic longitudinal datasets under different censoring mechanisms:

- MCAR (Missing Completely At Random)
- MAR (Missing At Random)
- Informative censoring

---

## 4.2 Baseline Methods

- Standard DBN (no censoring adjustment)
- IPCW-DBN (proposed method)
- Alternative weighting-based approaches

---

## 4.3 Evaluation Metrics

Model performance is evaluated using:

- Structural Hamming Distance (SHD)
- Precision and Recall of learned edges
- Log-likelihood under censoring
- Stability across repeated simulations

---

# 5. Key Results

- IPCW-DBN consistently reduces bias under informative censoring
- Improved edge recovery compared to standard DBN
- Higher structural stability under increasing censoring intensity
- Robust performance across different censoring mechanisms

---

6. Interpretation

The proposed IPCW-DBN framework provides a principled way to correct for censoring bias in causal structure learning.


Key insights:

IPCW corrects selection bias induced by informative censoring
Structure learning is reformulated as a weighted likelihood optimization problem
Performance gains are most significant under strong censoring mechanisms
8. Limitations and Future Work
Extension to nonlinear causal structures
Theoretical guarantees under high-dimensional settings
Improved IPCW estimation under model misspecification
Application to real-world clinical or transportation datasets
