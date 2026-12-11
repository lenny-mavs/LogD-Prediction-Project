# LogD Lipophilicity Prediction using Molecular Descriptors

This repository evaluates and compares machine learning approaches to predict the octanol-water distribution coefficient at pH 7.4 (**LogD**) utilizing structural RDKit descriptors computed from SMILES strings.

## Project Overview

Lipophilicity (measured as LogD) is a key physicochemical property in drug discovery, directly influencing ADME (Absorption, Distribution, Metabolism, and Excretion) profiles and pharmacokinetics.

We benchmarked a baseline **Linear Regression** model against a non-linear **XGBoost Regressor** to evaluate how effectively classical molecular descriptors capture distribution tendencies.

---

## Dataset & Features

The dataset is sourced from **MoleculeNet** (via `scikit-fingerprints`). It comprises **4,200 unique compounds** with experimental LogD values measured at pH 7.4.
It can be found at https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_Lipophilicity

### Calculated RDKit Descriptors (9 Features)
To represent structural properties, we extracted the following features:
1. **MolLogP**: Estimated octanol-water partition coefficient.
2. **MinPartialCharge**: The minimum partial charge across all atoms (polar/basic indicator).
3. **MaxPartialCharge**: The maximum partial charge across all atoms (polar/acidic indicator).
4. **NumHDonors** / **NumHAcceptors**: Counts of hydrogen bond donors and acceptors.
5. **TPSA**: Topological Polar Surface Area.
6. **MolWt** / **HeavyAtomMolWt**: Molecular mass representations.
7. **MolMR**: Molar Refractivity.

---

## Performance Summary

Using an 80/20 train-test split, we obtained the following evaluation metrics:

| Model | Root Mean Squared Error (RMSE) | Coefficient of Determination ($R^2$) |
| :--- | :---: | :---: |
| **Linear Regression (Baseline)** | 1.0321 | 0.2656 |
| **XGBoost Regressor** | **0.7862** | **0.5738** |

### Key Findings
* **Non-linearity:** Transitioning to XGBoost yielded a **~24% reduction in RMSE** and more than doubled the explained variance ($R^2$ jumping from 26.6% to 57.4%). This highlights the necessity of non-linear models for modeling complex molecular structures.
* **Feature Importance:** Feature importance extraction from XGBoost indicates that predictions are heavily dominated by **electrostatics and hydrogen bonding** features (`MinPartialCharge` at ~17.7%, `MolLogP` at ~17.5%, and `MaxPartialCharge` at ~15.3%) rather than mass and size dimensions.

---

## Visualizations

### 1. Model Parity Plot
*Shows actual vs. predicted LogD values for both Linear Regression and XGBoost. The XGBoost model clusters much more tightly around the $y=x$ ideal prediction line.*

![Model Parity Plot](images/model_comparison.png)

### 2. Feature Importances
*Shows the relative influence of each molecular feature within the tree ensemble.* 

![Feature Importances](images/feature_importance.png)

### 3. Residual Diagnostics
*Illustrates where the model systematically underperforms at extreme LogD ranges.*

![Residuals](images/residual_analysis.png)

---

## Error Diagnostics & Underperformance

Our residual analysis ($Residual = Actual - Predicted$) revealed systematic boundaries where the model underperforms:
* **Extremes Bias:** The model tends to overpredict highly hydrophilic compounds ($LogD < 0.5$) and underpredict highly lipophilic compounds ($LogD > 3.5$).
* **Charged Species:** Molecules containing formal charges (e.g., quaternary amines, strong ionic species) display the highest residuals, indicating the 9 standard descriptors do not fully model localized electrostatic environments.

---

