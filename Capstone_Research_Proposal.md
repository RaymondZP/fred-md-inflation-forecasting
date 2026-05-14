# Capstone Research Proposal — Macroeconomic Regression

## Three Research Question Options

Below are three research questions in macroeconomics & policy, each paired with a high-quality dataset suitable for a regression-based ML model.

---

### Option 1 (Recommended): Predicting U.S. Inflation Using Macroeconomic Indicators

**Research Question:** *Can we accurately predict the monthly U.S. inflation rate (CPI) using labor market, housing, money supply, interest rate, and output indicators?*

**Dataset:** FRED-MD — A Monthly Database for Macroeconomic Research
- **Source:** Federal Reserve Bank of St. Louis
- **Link:** https://www.stlouisfed.org/research/economists/mccracken/fred-databases
- **Size:** ~780 monthly observations (1959–present), 127–135 variables
- **Format:** CSV (updated monthly)
- **Variable categories:** Output & income, labor market, housing, consumption/orders/inventories, money & credit, interest & exchange rates, prices, stock market

**Why this dataset?**
- Extremely well-suited for the capstone: 780+ observations far exceed the 60-observation minimum, and 130+ features provide rich material for feature selection and EDA.
- Used in published academic research (McCracken & Ng, 2016, *Journal of Business & Economic Statistics*) — citing this adds credibility to your project.
- Clean, standardized, and professionally maintained by the Fed — minimal missing data and noise.
- Predicting inflation is a classic, policy-relevant macro question with clear real-world significance.
- The dataset includes suggested transformation codes for each variable, which simplifies preprocessing.

**Modeling approach:** Use features from labor market (unemployment, employment), money & credit (M1, M2), interest rates (federal funds rate, Treasury yields), and output (industrial production) to predict CPI inflation. Suitable models include Ridge/Lasso regression, Random Forest, Gradient Boosting, or an ensemble.

---

### Option 2: Predicting GDP Growth Across Countries Using Economic and Development Indicators

**Research Question:** *What macroeconomic factors (trade openness, inflation, government expenditure, FDI, education) best predict GDP growth rates across countries?*

**Dataset:** Global Economic Indicators (2010–2025) — World Bank
- **Source:** World Bank Open Data, hosted on Kaggle
- **Link:** https://www.kaggle.com/datasets/tanishksharma9905/global-economic-indicators-20102025
- **Alternative primary source:** https://data.worldbank.org/
- **Size:** 190+ countries x 15 years, multiple economic indicators
- **Format:** CSV

**Why this dataset?**
- Cross-country panel data offers rich variation and enough observations for ML models.
- Clear policy relevance — understanding growth drivers informs development policy.
- World Bank data is a trusted, frequently-cited source.

**Trade-off:** Cross-country data can have more missing values for developing nations, requiring careful imputation. Also, panel data (country + time) adds complexity to the modeling approach.

---

### Option 3: Forecasting the U.S. Unemployment Rate from Macroeconomic and Financial Variables

**Research Question:** *Can financial market indicators (yield curve, stock returns, credit spreads) predict changes in the U.S. unemployment rate 3–6 months ahead?*

**Dataset:** FRED-QD — A Quarterly Database for Macroeconomic Research
- **Source:** Federal Reserve Bank of St. Louis
- **Link:** https://www.stlouisfed.org/research/economists/mccracken/fred-databases
- **Size:** ~260 quarterly observations (1959–present), 248 variables
- **Format:** CSV (updated quarterly)

**Why this dataset?**
- The yield curve as a recession/unemployment predictor is a well-known relationship in finance — gives you a strong theoretical foundation.
- 248 variables provide ample features for feature selection exercises.
- Quarterly frequency is natural for macro policy analysis.

**Trade-off:** Fewer observations (260 vs. 780 in FRED-MD) due to quarterly frequency. Still well above the 60-observation requirement, but less data for training complex models.

---

## My Recommendation

**I recommend Option 1: Predicting U.S. Inflation Using FRED-MD.** Here's why it's the strongest choice for your capstone:

1. **Dataset quality is exceptional** — professionally maintained, minimal missing data, standardized transformations, and 780+ monthly observations with 130+ features.
2. **Perfect scope for the project** — inflation prediction is specific, measurable, and allows a clear regression target (CPI or PCE price index).
3. **Rich EDA opportunities** — 8 variable categories allow compelling visualizations (correlations across sectors, time-series trends, feature importance).
4. **Feature selection is natural** — with 130+ variables, you can demonstrate dimensionality reduction (PCA, Lasso, mutual information) convincingly.
5. **Academic credibility** — the dataset itself has a published paper you can cite, and inflation forecasting is a well-studied area with benchmarks to compare against.
6. **Policy relevance** — inflation is among the most-discussed macroeconomic issues, making your 10-minute presentation engaging for the audience.
7. **Deployment-friendly** — a trained model that takes a handful of macro inputs and predicts next-month inflation is straightforward to deploy as a web app.

---

## Next Steps

Once you approve a research question, I can help you with:
- Downloading and loading the dataset
- Exploratory Data Analysis (EDA) in a Jupyter Notebook
- Feature selection and engineering
- Building and evaluating the predictive ML model
- Preparing the presentation slides
