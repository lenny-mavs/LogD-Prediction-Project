# LogD Lipophilicity Prediction using Molecular Descriptors

This repository holds an attempt to apply gradient-boosted decision trees (**XGBoost Regressor**) and **Linear Regression** to predict experimental octanol-water distribution coefficients at pH 7.4 (**LogD**) using structural molecular descriptors from the [MoleculeNet Lipophilicity dataset](https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_Lipophilicity).

## Overview

An **XGBoost Regressor** trained on nine RDKit physicochemical descriptors achieved a test **RMSE of 0.7862** and **$R^2$ of 0.5738**, cutting prediction error by **23.8%** and more than doubling explained variance compared to a **Linear Regression** baseline ($\text{RMSE} = 1.0321$, $R^2 = 0.2656$). The task is to predict continuous aqueous-organic distribution coefficients ($\text{LogD}$ at pH 7.4)—a critical ADME property in drug discovery—directly from molecular SMILES strings. To model partitioning behavior, we extracted nine 2D constitutional, topological, and electronic descriptors in RDKit and compared linear and tree-based ensemble regressors on an 80/20 train-test split.

---

## Data

The dataset comes from the **MoleculeNet Lipophilicity** benchmark hosted on Hugging Face (`scikit-fingerprints/MoleculeNet_Lipophilicity`) in CSV format.

* **Size & Features:** 4,200 unique small molecules represented as SMILES strings (`0` categorical features; `9` engineered numerical features).
* **Target Variable:** Continuous experimental `LogD` values measured at physiological $\text{pH} = 7.4$, spanning `-1.50` to `4.50` ($\mu = 2.19$, $\sigma = 1.20$).
* **Data Split:** After cleaning, the 4,199 valid molecules were split 80/20 into **3,359 training** samples and **840 held-out test** samples.

### Preprocessing and Clean-Up

All preprocessing steps are implemented in `LogD_Prediction.ipynb`:

1. **Target Standardization:** Renamed the raw `label` column to `LogD` for clarity.
2. **Constant Column Removal:** Verified that all measurements were recorded at $\text{pH} = 7.4$ and excluded `pH` from model features because a zero-variance constant provides no predictive signal.
3. **Molecule Object Cleanup:** Generated RDKit `Mol` objects (`ROMol`) from SMILES strings to compute descriptors, then dropped the `ROMol` object column prior to model training.
4. **Missing Value Removal:** Dropped 1 compound (`4,200` $\rightarrow$ `4,199` rows) that produced a `NaN` Gasteiger partial charge (`MaxPartialCharge` / `MinPartialCharge`) during RDKit descriptor calculation.
5. **Feature Engineering (RDKit Descriptors):** Computed 9 domain-relevant numerical descriptors from each molecular graph—for example, `MolLogP` (Wildman-Crippen partition coefficient) and `MinPartialCharge` (minimum Gasteiger atomic charge, e.g., `-0.495` for carboxylic acid/sulfonamide oxygens in compound 1) to capture hydrophobic partitioning and pH 7.4 ionization sensitivity:
   * **Lipophilicity & Polarizability:** `MolLogP`, `MolMR`
   * **Electrostatics & Hydrogen Bonding:** `MinPartialCharge`, `MaxPartialCharge`, `NumHDonors`, `NumHAcceptors`, `TPSA`
   * **Molecular Size:** `MolWt`, `HeavyAtomMolWt`

---

## Data Visualization

To inspect feature separability prior to modeling, molecules were grouped into hydrophilic ($\text{LogD} < 2.0$, $n = 1,648$) and lipophilic ($\text{LogD} \ge 2.0$, $n = 2,551$) regimes using normalized histograms (`density=True`) with shared bins:

![Normalized Feature Distributions](images/feature_distributions.png)

* **`MolLogP` (Strong Separator):** Lipophilic compounds ($\text{LogD} \ge 2.0$) shift substantially toward higher `MolLogP` values compared to hydrophilic compounds, confirming baseline partitioning correlation.
* **`MinPartialCharge` (Moderate Separator):** Strongly negative partial charges cluster in the low-LogD regime where polar and ionizable groups increase aqueous solubility.
* **`MolWt` (Weak Separator):** Molecular weight distributions overlap heavily across both LogD regimes, showing that size alone does not govern octanol-water distribution.

---

## Problem Formulation

* **Inputs & Output:** Each molecule is mapped to a 9-dimensional numerical feature vector $\mathbf{x} \in \mathbb{R}^9$ to predict a scalar continuous target $y = \text{LogD} \in \mathbb{R}$.
* **Models & Rationale:**
  1. **Linear Regression (Baseline):** Chosen as an interpretable lower-bound benchmark assuming additive linear contributions from each descriptor.
  2. **XGBoost Regressor:** Chosen because $\text{LogD}$ depends on non-linear interactions between neutral lipophilicity (`MolLogP`) and ionizable polar groups (`MinPartialCharge`, `MaxPartialCharge`, `TPSA`) that linear models cannot capture.
* **Key Settings:** Default `scikit-learn` `LinearRegression` and `xgboost.XGBRegressor` (`n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `random_state=42`).

---

## Training

Training on 3,359 tabular rows completed in under 2 seconds on CPU. The primary modeling challenge was that `MolLogP` estimates neutral-state partitioning, whereas experimental `LogD` at pH 7.4 reflects partial ionization of acids and bases. Providing Gasteiger partial charge extrema (`MinPartialCharge`, `MaxPartialCharge`) alongside `TPSA` enabled XGBoost to learn non-linear ionization corrections without explicit $\text{p}K_a$ labels.

---

## Performance Comparison

Models were evaluated on the held-out test set ($n = 840$) using **Root Mean Squared Error (RMSE)**—the standard MoleculeNet benchmark metric for Lipophilicity—and the **Coefficient of Determination ($R^2$)**:

$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}, \qquad R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

| Model | Test RMSE ($\downarrow$) | Test $R^2$ ($\uparrow$) |
| :--- | :---: | :---: |
| **Linear Regression (Baseline)** | 1.0321 | 0.2656 |
| **XGBoost Regressor** | **0.7862** | **0.5738** |

### Model Parity Plot
XGBoost predictions align much more tightly along the $y = x$ identity line across the full `-1.5` to `4.5` range, whereas Linear Regression compresses predictions toward the sample mean (`1.0` to `3.5`).

![Model Parity Plot](images/model_comparison.png)

### Feature Importances
Gain-based feature importance confirms that XGBoost relies primarily on electronic and partitioning descriptors—`MinPartialCharge` (~17.7%), `MolLogP` (~17.5%), and `MaxPartialCharge` (~15.3%)—while molecular mass descriptors (`MolWt`, `HeavyAtomMolWt`) contribute least.

![Feature Importances](images/feature_importance.png)

### Residual Diagnostics
Residuals ($y - \hat{y}$) are approximately centered at zero, but show systematic regression-to-the-mean bias at the extremes: overpredicting strongly hydrophilic compounds ($\text{LogD} < 0.5$) and underpredicting strongly lipophilic compounds ($\text{LogD} > 3.5$).

![Residuals](images/residual_analysis.png)

---

## Conclusions and Future Work

* **Conclusions:** Classical 2D RDKit descriptors combined with gradient boosting substantially outperform linear regression ($\text{RMSE}$ reduced from `1.0321` to `0.7862`), confirming that electrostatic and hydrogen-bonding features carry critical non-linear signal for $\text{LogD}$ prediction. However, global whole-molecule descriptors alone leave ~43% of target variance unexplained, particularly for strongly ionized or zwitterionic species.
* **Future Work:**
  1. **Substructure Fingerprints:** Append 1024- or 2048-bit Morgan fingerprints (ECFP4) to capture local functional groups (e.g., carboxylic acids, aliphatic amines, sulfonamides) that dictate $\text{p}K_a$ shifts.
  2. **pH 7.4 Protonation Enumeration:** Enumerate dominant microspecies at pH 7.4 prior to descriptor calculation.
  3. **Hyperparameter Tuning & Cross-Validation:** Use 5-fold scaffold-split cross-validation with tuned tree depth, subsampling, and L1/L2 regularization to reduce extreme-value variance.

---

## How to Reproduce Results

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/lenny-mavs/LogD-Prediction-Project
   cd LogD-Prediction-Project
   pip install -r requirements.txt

---
## Citations

1. Wu, Z., Ramsundar, B., Feinberg, E. N., et al. (2018). *MoleculeNet: a benchmark for molecular machine learning*. Chemical Science, 9(2), 513–530.
2. Landrum, G. *RDKit: Open-Source Cheminformatics Software* (`https://www.rdkit.org`).
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.
4. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

