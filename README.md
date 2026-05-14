# U.S. Inflation Forecasting from High-Dimensional Macro Data

> Master's Capstone Project — **Grade: A (94/100)**
> Econ 6140, Machine Learning and Data Science in Economics
> Washington University in St. Louis · Spring 2026

End-to-end forecasting pipeline on **FRED-MD** (120+ monthly macroeconomic indicators, 1959–2026), benchmarking Lasso / Ridge / ElasticNet / PCR / Decision Tree / Random Forest against simple AR(1) and historical-mean baselines. All models implemented from scratch in NumPy — no scikit-learn, no statsmodels.

---

## Central finding

Across nine models trained on 1960–2019 data, **none beats the AR(1) or historical-mean baselines on the 2020–2026 out-of-sample window**. Every flexible / regularized model exhibits a **−1.56 to −2.58 percentage-point bias** during the 2021–23 inflation surge, then symmetrically flips to **+0.36 to +1.74** bias post-2024.

This is not model failure. It is the textbook signature of an **out-of-distribution shock**: the joint distribution of (FRED-MD features, target) in 1960–2019 has very little density in the supply-shock × high-volatility region of feature space that 2021–23 inhabits.

The project provides three views of the same diagnosis:

| View | Where | Evidence |
|---|---|---|
| Target distribution shifts | §10 | 2021–23 inflation magnitudes regularly seen in 1970s, **absent** from Great Moderation training window |
| Per-feature attribution | §7 | SHAP decomposition of May 2022 sums to 2.74% (vs. realized 14.98%) — **12-pp gap unattributable** to any observed regressor |
| Aggregate forecast errors | §8 | Universal one-sided bias during surge across all 7 linear/ML models |

---

## Notebook tour

**Open [`modeling.ipynb`](modeling.ipynb) directly on GitHub** — Jupyter renders all figures inline.

| Section | Content |
|---|---|
| §1–4 | Data prep (official McCracken-Ng tcodes, multi-horizon targets, CPI/PCE leakage screen) + model training |
| §5 | Residual diagnostics — Durbin-Watson, Ljung-Box, Newey-West HAC |
| §6 | Was the 2021–23 surge predictable? *(directionally yes, magnitude no)* |
| **§7** | **SHAP attribution** — closed-form $\phi_j = \hat\beta_j(x_j - \mathbb{E}[X_j])$, regime-segmented driver mix, May 2022 waterfall |
| **§8** | **Out-of-sample diagnostics** — error distributions, QQ-plots, bias × regime, calibration scatter |
| §9 | Reproducibility & deployment notes |
| **§10** | **Inflation regime context (extended EDA)** — historical regime shading, distribution by era, rolling volatility |

For upstream feature engineering and Lasso path analysis, see [`feature_selection.ipynb`](feature_selection.ipynb).

---

## Methodology highlights

- **Multi-horizon forecasting** at $h = 1, 3, 6, 12$ months — annualized $h$-step inflation: $y_{t+h} = (1200/h) \cdot \Delta_h \log \text{CPI}_t$
- **Leakage prevention**: all CPI/PCE-family variables dropped from predictor set (45+ columns removed) — model cannot use contemporaneous prices to predict future prices
- **Time-series cross-validation** with 5 expanding-window folds for penalty selection
- **HAC inference**: Newey-West standard errors with lag $2h$ for overlapping multi-step forecasts (Bauer & Hamilton, 2017)
- **From-scratch implementations**: Lasso (cyclic coordinate descent), Ridge, ElasticNet, PCR, Decision Tree, Random Forest, Newey-West, Ljung-Box, Durbin-Watson, and SHAP attribution — model fitting depends only on NumPy

---

## Reproduce

```bash
git clone https://github.com/RaymondZP/fred-md-inflation-forecasting.git
cd fred-md-inflation-forecasting
pip install -r requirements.txt

# Option 1: use the pre-cleaned FRED-MD vintage shipped with the repo
jupyter notebook modeling.ipynb

# Option 2: fetch the latest FRED-MD vintage from St. Louis Fed and re-clean
python download_data.py
jupyter notebook modeling.ipynb
```

The cleaned data file (`eda_output/fred_md_cleaned.csv`) is included so the notebook runs immediately after cloning. The `download_data.py` script is provided for users who want to update to the latest FRED-MD monthly vintage.

---

## Repository layout

```
fred-md-inflation-forecasting/
├── modeling.ipynb              ← Main analysis (§1–10)
├── feature_selection.ipynb     ← Feature selection & upstream EDA
├── download_data.py            ← Reproducible data fetch from St. Louis Fed
├── requirements.txt
├── README.md
└── eda_output/
    ├── fred_md_cleaned.csv     ← Cleaned FRED-MD vintage
    ├── data_cleaning_report.txt
    ├── summary_statistics.csv
    └── *.png                   ← EDA visualizations
```

---

## References

- McCracken, M. W. & Ng, S. (2016). *FRED-MD: A Monthly Database for Macroeconomic Research.* **Journal of Business & Economic Statistics**, 34(4). [St. Louis Fed databases](https://research.stlouisfed.org/econ/mccracken/fred-databases/).
- Bernanke, B. & Blanchard, O. (2023). *What Caused the U.S. Pandemic-Era Inflation?* NBER Working Paper 31417.
- Lundberg, S. M. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
- Newey, W. K. & West, K. D. (1987). *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix.* **Econometrica**.

---

## Author

**Raymond Zhou (周锐鹏 / Ruipeng Zhou)**
Master of Arts in Economics, Washington University in St. Louis
[ruipeng@wustl.edu](mailto:ruipeng@wustl.edu) · [github.com/RaymondZP](https://github.com/RaymondZP)
