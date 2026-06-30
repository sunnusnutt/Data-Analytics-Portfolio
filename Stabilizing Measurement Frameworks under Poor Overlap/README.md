# Stabilizing Measurement Frameworks under Poor Overlap

This repository develops a set of methods for **stabilizing statistical measurement under poor covariate overlap** in observational studies.

Poor overlap can lead to:
- unstable inverse probability weights  
- high-variance estimators  
- unreliable causal or treatment effect estimates  

This project proposes a unified framework to improve estimation stability across different modeling settings.

---

## Key Idea

We focus on improving robustness of estimation when common support is weak by:

- Controlling instability from extreme weights  
- Improving numerical stability of estimators  
- Supporting both low-dimensional and high-dimensional settings  
- Extending to nonlinear and bounded outcome models  

---

## Methodological Scope

The framework includes implementations for:

- Linear models with TMLE-based adjustments  
- Nonlinear outcome models  
- Bounded outcome settings  
- High-dimensional covariates  
- Double Machine Learning (DML) / IRM  
- Oracle benchmark learners  
- TMLE with constrained efficiency updates  

---

## Repository Structure

```
Stabilizing Measurement Frameworks under Poor Overlap/

├── code/
│   ├── 00_utils.r
│   ├── 01_linear_final_R_with_tmle4.R.r
│   ├── 02_nonlinear_final_with_tmle4.R.r
│   ├── 03_bounded_final_with_tmle4.R.r
│   ├── 04_highdim_final_with_tmle4.R.r
│   ├── double_ml_irm.r
│   ├── oracle_learners.R.r
│   ├── tmle_functions_with_n_only_ess_constrained_fixed.R.r
│   ├── visualisation.R
│   ├── simulation_visualisation/
│
├── README.md
├── Description_poster.pdf
├── Stabilizing Measurement Frameworks under Poor Overlap_viz.html
``` 

---

## Key Components

### 1. Estimation Frameworks

- Linear models with TMLE-based corrections
- Nonlinear response models
- Bounded outcome formulations
- High-dimensional covariate settings

### 2. Causal / Semi-parametric Methods

- Double Machine Learning (DML / IRM)
- Targeted Maximum Likelihood Estimation (TMLE)
- Oracle benchmark estimators

### 3. Stability Enhancements

- Efficiency-constrained TMLE updates
- Variance stabilization under weak overlap
- Robust weighting adjustments

---

## Visualization Dashboard

The project includes an interactive visualization dashboard summarizing simulation results and estimator performance.

### 📊 Dashboard Preview
<img width="1257" height="707" alt="스크린샷 2026-06-30 오후 11 29 11" src="https://github.com/user-attachments/assets/c930f00c-d3e7-4ee3-ab5a-97df3daa283e" />


Alternatively, view the full interactive version:

👉 **Stabilizing Measurement Frameworks under Poor Overlap_viz.html**

---

## Outputs

- Simulation results across multiple overlap regimes  
- Performance comparison of estimators  
- Stability analysis under extreme weighting  
- Visualization dashboard (HTML)

---

## Interpretation

The framework demonstrates that:

- Standard weighting estimators become unstable under poor overlap  
- TMLE and DML-based corrections improve robustness  
- Constrained efficiency updates reduce variance inflation  
- Performance gains are consistent across linear, nonlinear, and high-dimensional settings  

---

## Files Description

- `00_utils.r` : Utility functions and preprocessing tools  
- `01_linear_final_R_with_tmle4.R.r` : Linear model implementation  
- `02_nonlinear_final_with_tmle4.R.r` : Nonlinear model implementation  
- `03_bounded_final_with_tmle4.R.r` : Bounded outcome model  
- `04_highdim_final_with_tmle4.R.r` : High-dimensional setting  
- `double_ml_irm.r` : Double machine learning implementation  
- `oracle_learners.R.r` : Oracle benchmark models  
- `tmle_functions_with_n_only_ess_constrained_fixed.R.r` : TMLE core functions  
- `visualisation.R` : Plotting and visualization tools  
- `simulation_visualisation/` : Simulation result figures  

---

## Supplementary Materials

- `Description_poster.pdf` : Summary poster of methodology and findings  
- `Stabilizing Measurement Frameworks under Poor Overlap_viz.html` : Interactive visualization dashboard
