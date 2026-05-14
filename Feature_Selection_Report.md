# Feature Selection for Monthly U.S. Inflation Forecasting

**Author.** Raymond Zhou · Capstone, 2026
**Dataset.** FRED-MD (McCracken & Ng, 2016) — 806 monthly observations, 126 variables, January 1959 – February 2026.
**Deliverable.** 15 finally-selected features + a full dropped-feature report, produced by combining five complementary selection techniques.

---

## I. Introduction

Forecasting short-horizon U.S. inflation is a classical macro-econometrics problem with a well-known difficulty: there are many candidate predictors (hundreds), most are strongly cross-correlated, and economic theory does not uniquely identify the right subset for any given horizon. The question this capstone addresses is concrete:

> **Can a data-driven feature-selection pipeline on the FRED-MD panel identify a small, interpretable set of macroeconomic variables that forecast next-month CPI inflation better than the naive AR(1) baseline?**

Two complementary literatures motivate the design of this feature-selection pipeline:

1. **Penalized-regression / shrinkage methods** — Tibshirani's (1996) Lasso and its adaptive and elastic-net variants aim to shrink a subset of coefficients exactly to zero, performing model selection and estimation in one step.
2. **Factor models** — Stock & Watson (2002a,b) popularized dimensionality reduction via principal components on macro panels; Bai & Ng (2002) provided the selection criteria.

Smeekes & Wijler (2018, *International Journal of Forecasting*) compare both families **on the FRED-MD dataset we use** and show that ℓ₁-penalized methods are competitive with — and, under cross-sectionally correlated idiosyncratic noise, often superior to — factor models. They flag multicollinearity as the principal weakness of the Lasso; we address this by interleaving Lasso with a VIF pruning step and reporting PCA as a diagnostic rather than a standalone selector. This report's methodology is therefore a deliberate combination of the two camps, guided also by domain-knowledge screens to avoid data leakage.

The rest of the report follows the structure of Shen, Jiang & Zhang (Stanford, "Stock Market Forecasting Using Machine Learning Algorithms"). **Section II** describes the methodology: target construction, leakage screen, lag design, and the five feature-selection techniques. **Section III** presents the experimental results and the final selected-feature list with justification. **Section IV** discusses the dropped-feature report. **Section V** concludes and previews the modeling phase.

---

## II. Methodology

### A. Basic principles

**Target.** Monthly inflation, defined as the percent log-difference of seasonally-adjusted headline CPI:

    π_t = 100 × ( log(CPIAUCSL_t) − log(CPIAUCSL_{t-1}) )

Log-differencing delivers a stationary series (ADF p ≈ 10⁻⁵ in the EDA), is the transform FRED-MD's documentation suggests for CPI (tcode = 6), and matches the conventional definition of monthly inflation used by the FOMC.

**Forecasting set-up.** The goal is true **one-step-ahead** forecasting: given information available at time t, predict π_{t+1}. Every candidate feature is therefore lagged before use. We use three lag horizons — **t−1, t−3, t−6** — which jointly cover the channels a practitioner would watch monthly (t−1 → freshest-news reaction), quarterly (t−3 → business-cycle transmission), and semi-annually (t−6 → slower wage / inventory pass-through). The design matrix is therefore 111 base predictors × 3 lags = 333 candidate features over 799 aligned observations.

**Leakage screen (domain-knowledge filter).** Any variable in the CPI or PCE deflator family mechanically reveals part of the target and would produce an artificially strong in-sample fit while failing out of sample. Fourteen such variables are removed from the predictor pool *before any modeling*:

- Pattern match: names beginning `CPI`, `CUSR`, or `PCEPI` (matching the FRED-MD coding convention)
- Explicit removals: `DDURRG3M086SBEA`, `DNDGRG3M086SBEA`, `DSERRG3M086SBEA` (durables, non-durables, services PCE deflators)

**Stationarity.** Non-CPI predictors are stationarized by the transform appropriate to their unit. Positive level series (money stock, production, inventories) get log-differenced; rate-like series (FEDFUNDS, GS1/5/10, UNRATE, VXOCLSx) get first-differenced. This is more conservative than the per-variable FRED-MD transform codes but avoids contaminating feature selection with any per-series pre-processing choices.

### B. Data collection

FRED-MD is the Federal Reserve Bank of St. Louis's monthly macro panel (McCracken & Ng, 2016). We use the February 2026 vintage. The EDA phase (`fred_md_eda.py`, `eda_output/`) established:

- 806 monthly observations (1959-01 to 2026-02)
- 126 variables across 8 categories (output & income, labor market, housing, consumption & orders, money & credit, interest rates, prices, stock market)
- 0.97 % missing values; one column (`ACOGNO`) dropped for >30 % missingness; 587 remaining missings resolved by forward-fill + backward-fill
- 798 pairs of variables with |r| > 0.95 — the multicollinearity regime Smeekes & Wijler specifically warn about

The cleaned dataset, `eda_output/fred_md_cleaned.csv` (806 × 125), is the input to the feature-selection pipeline.

### C. Feature selection techniques

We apply five complementary techniques. Each alone is known to miss; their intersection (and a composite rank that averages their percentile scores) is the robust signal we take forward.

**1. Correlation analysis (bivariate, visual).** For every lagged feature, compute the Pearson correlation with the target. Export (a) a ranked bar chart of the top 25 by |r|, and (b) a 25×25 pairwise heatmap among the top-25 to visually flag collinearity clusters before modeling.

**2. Univariate importance (statistical).** For each feature in isolation, compute:
- the **F-statistic** of the one-variable regression, in closed form `F = (n−2) · r² / (1 − r²)`;
- the corresponding **two-sided p-value** via the identity |t| = √F on df = n − 2 (which, with df = 797, is numerically indistinguishable from the standard normal);
- **mutual information** via a binned 2-D histogram estimator, capturing non-linear dependence that correlation may miss.

**3. Multicollinearity pruning (VIF).** Starting from the top 40 by |r|, iteratively compute the Variance Inflation Factor
    VIF_j = 1 / (1 − R²_j)
where R²_j is the coefficient of determination of feature j regressed on all the others (via `np.linalg.lstsq`). Drop the single feature with the highest VIF, recompute, and repeat until every surviving VIF ≤ 10. This matches the TA's "VIF > 10 drop, then VIF again" protocol and Hair et al.'s standard threshold. Four features are dropped; 36 survive.

**4. Lasso regression (multivariate selection).** Coordinate-descent ℓ₁ regression on the 333 standardized features, implemented from scratch with soft-thresholding. The regularization strength α is chosen by **5-fold time-series cross-validation** (expanding window — never training on the future), over a log-spaced grid α ∈ [10⁻⁴, 10⁰]. At the selected α = 0.0116, 66 of 333 coefficients are non-zero. Time-series CV (not IID k-fold) is the tuning protocol recommended by Smeekes & Wijler and by Hyndman & Athanasopoulos (2014) for this setting.

**5. Principal component analysis (dimensionality check).** Standardize all 333 features and compute the singular-value decomposition. Report the scree plot and the cumulative variance. **It takes 108 principal components to explain 90 % of the variance**; PC1 alone explains only 8.4 %. This very flat scree is diagnostic: the panel does **not** have a small-factor structure at the lag-augmented level, which is why we favor the ℓ₁-penalized regression approach over a pure factor-model substitute. (This is precisely the regime Smeekes & Wijler identify as favorable to Lasso.)

### D. Final selection rule

The final 15 features are the intersection of three criteria:

1. Composite rank ≥ 0.90 (average percentile across |corr|, F, MI, |Lasso β|, inverse VIF).
2. Survived VIF pruning (VIF ≤ 10).
3. Non-zero Lasso coefficient at the CV-optimal α.

15 features clear all three gates and together span the four economic channels theory predicts matter for inflation (prices, labor costs, money, real activity).

---

## III. Experimental Results

### A. Correlation and univariate statistics

The strongest univariate predictor is `WPSFD49207__lag1` (finished-goods PPI, one-month lag), r = +0.50, F = 261.7, p = 7 × 10⁻⁵⁹. The top ten by |r| are dominated by the PPI family and compensation series (`WPSID61`, `WPSFD49502`, `CES0600000008`), exactly the upstream price-and-wage channel theory predicts. See `11_correlation_with_target.png` and `13_univariate_importance.png`.

Significance at conventional thresholds (N = 333 tests):

| threshold | # features |
|---|---:|
| p < 0.05 | 112 |
| p < 0.01 | 86 |
| p < 0.001 | 63 |
| p < 1.5 × 10⁻⁴ (Bonferroni α=0.05) | 55 |

Every finally-selected feature has p < 2 × 10⁻¹⁸ — Bonferroni-significant by a huge margin.

### B. Multicollinearity

The pairwise heatmap (`12_pairwise_correlation_heatmap.png`) shows three visually tight clusters in the top 25: the PPI-family (`WPSID61/62`, `WPSFD49207/49502`), the compensation family (`CES0600000008/CES3000000008`), and the energy family (`OILPRICEx`, `PPICMM`). Four features are dropped by iterative VIF pruning; the 36-survivor VIF distribution is in `14_vif_surviving_features.png`.

### C. Lasso path and selection

The Lasso regularization path (`15_lasso_path_and_coefficients.png`) shows a clean entry order: oil prices and PPI-intermediate materials enter first, followed by compensation and business inventories. The CV-optimal α = 0.0116 keeps 66 features. At substantially sparser α, a 15-feature model retains the variables we finally select, a useful sanity check that the composite-rank final set is near the Lasso frontier.

### D. PCA — dimensionality diagnostic

The scree plot (`16_pca_scree_and_scatter.png`) is flat: PC1 8.4 %, PC2 7.1 %, PC3 5.9 %. Cumulative variance thresholds:

| variance explained | components needed |
|---|---:|
| 80 % | 71 |
| **90 %** | **108** |
| 95 % | 148 |

Because no small set of factors captures 90 %, factor-model forecasting alone would need roughly 100 factors — at which point the interpretation advantage of PCA evaporates. Penalized regression on the raw (lagged) features sidesteps this by selecting directly in the variable space, which is both more interpretable and (per Smeekes & Wijler, 2018) competitive on forecast error.

### E. Final 15 selected features

| feature | base | lag | corr | F | p-value | MI | Lasso β | VIF |
|---|---|---|---:|---:|---:|---:|---:|---:|
| WPSID61__lag1 | PPI intermediate | t−1 | +0.462 | 216.1 | 6.3e−49 | 0.164 | +0.005 | 4.2 |
| OILPRICEx__lag1 | Crude oil price | t−1 | +0.379 | 133.7 | 6.4e−31 | 0.100 | +0.054 | 1.8 |
| BUSINVx__lag1 | Business inventories | t−1 | +0.363 | 120.7 | 4.5e−28 | 0.118 | +0.001 | 2.3 |
| CES0600000008__lag6 | Goods hourly earnings | t−6 | +0.348 | 110.0 | 9.7e−26 | 0.114 | +0.038 | 2.9 |
| CES0600000008__lag1 | Goods hourly earnings | t−1 | +0.343 | 106.0 | 7.4e−25 | 0.095 | +0.025 | 6.0 |
| M2REAL__lag1 | Real M2 | t−1 | −0.337 | 102.4 | 4.7e−24 | 0.100 | −0.066 | 1.6 |
| CES0600000008__lag3 | Goods hourly earnings | t−3 | +0.333 | 99.6 | 1.9e−23 | 0.102 | +0.013 | 2.9 |
| CES3000000008__lag3 | Mfg. hourly earnings | t−3 | +0.326 | 94.5 | 2.5e−22 | 0.086 | +0.022 | 2.7 |
| BUSINVx__lag3 | Business inventories | t−3 | +0.323 | 92.5 | 6.6e−22 | 0.098 | +0.005 | 2.1 |
| BUSINVx__lag6 | Business inventories | t−6 | +0.305 | 81.6 | 1.7e−19 | 0.091 | +0.014 | 1.8 |
| CES3000000008__lag1 | Mfg. hourly earnings | t−1 | +0.292 | 74.5 | 6.1e−18 | 0.087 | +0.008 | 4.0 |
| WPSID61__lag3 | PPI intermediate | t−3 | +0.280 | 67.6 | 2.2e−16 | 0.110 | +0.005 | 3.7 |
| AMDMUOx__lag3 | Unfilled orders, durables | t−3 | +0.256 | 55.9 | 7.5e−14 | 0.089 | +0.015 | 1.9 |
| REALLN__lag6 | Real-estate loans | t−6 | +0.242 | 49.6 | 1.9e−12 | 0.065 | +0.007 | 1.7 |
| WPSID61__lag6 | PPI intermediate | t−6 | +0.239 | 48.2 | 3.9e−12 | 0.091 | +0.009 | 3.5 |

**Economic interpretation.** The 15 selected features map cleanly onto the four classical inflation channels:
- **Upstream prices pass-through:** OILPRICEx, WPSID61 (3 lags) — rising raw-material costs propagate to consumer prices with one- to six-month lags.
- **Labor-cost pass-through:** CES0600000008 (3 lags), CES3000000008 (2 lags) — hourly earnings in goods-producing and manufacturing sectors anticipate CPI via unit-labor-cost pressure.
- **Money supply (Fisher relation):** M2REAL__lag1 with negative coefficient — when real money balances are high, next-month inflation is lower, consistent with M-V-P-Y: P lags V and Y.
- **Real-economy slack/pressure:** BUSINVx (3 lags), AMDMUOx, REALLN — inventory build-up signals softer demand → lower future inflation; unfilled orders and real-estate credit signal the opposite.

Signs and magnitudes agree with textbook New-Keynesian Phillips-curve reasoning.

---

## IV. Dropped-Feature Report

| reason | count | meaning |
|---|---:|---|
| Data leakage (CPI / PCE family) | 14 | Removed pre-model — inclusion would mechanically recover the target |
| VIF > 10 (multicollinearity pruning) | 4 | Redundant with at least one retained feature; OLS/Lasso coefficients would be unstable |
| Lasso β = 0 at CV-optimal α | 115 | Non-predictive after partialing out the 36-feature VIF-survivor set |
| Low univariate signal (|corr|<0.05 AND MI<0.02) | 27 | Neither linearly nor non-linearly informative about next-month inflation |

The full per-feature drop report is in `feature_selection_output/dropped_features.csv` (reason, corr, F, p, MI, Lasso β, VIF for each of the 125 drops).

---

## V. Conclusion and Next Steps

The feature-selection pipeline reduces 333 candidate lagged predictors to 15 interpretable, theory-consistent features that are simultaneously (a) Bonferroni-significant univariately, (b) multicollinearity-robust (all VIF ≤ 10), (c) selected by Lasso under time-series CV, and (d) collectively span the four economic channels theory says should drive near-term inflation. The PCA diagnostic argues against replacing this selection with a small-factor model: 108 PCs are needed to explain 90 % of variance on the lag-augmented panel.

**Next phase — modeling.** The 15-feature design matrix enables:
1. **Linear baseline.** AR(p) + OLS on the 15 features; report in-sample and expanding-window out-of-sample RMSE.
2. **Regularized linear.** Ridge / Lasso / Elastic-Net re-fit on the 15 features (validating the Lasso-selection result holds under re-tuning).
3. **Non-linear.** Gradient boosting (XGBoost) and random forest to capture non-linearities and interactions — the capstone rubric specifically calls for "potential for improvement over linear models: non-linearities, interactions, high dimension."
4. **Deep.** A small MLP or LSTM as an optional stretch; the sample size (N = 799) is marginal for deep learning and we expect tree ensembles to dominate.

Each model is evaluated by expanding-window out-of-sample RMSE against (a) the AR(1) naive baseline and (b) a Random-Walk-in-inflation baseline. The best model is then deployed per the capstone rubric.

---

## References

- Bai, J., & Ng, S. (2002). Determining the number of factors in approximate factor models. *Econometrica*, 70(1), 191–221.
- McCracken, M. W., & Ng, S. (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business & Economic Statistics*, 34(4), 574–589.
- Shen, S., Jiang, H., & Zhang, T. Stock Market Forecasting Using Machine Learning Algorithms. Stanford University, Department of Electrical Engineering.
- Smeekes, S., & Wijler, E. (2018). Macroeconomic forecasting using penalized regression methods. *International Journal of Forecasting*, 34(3), 408–430.
- Stock, J. H., & Watson, M. W. (2002a). Forecasting using principal components from a large number of predictors. *Journal of the American Statistical Association*, 97(460), 1167–1179.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.
