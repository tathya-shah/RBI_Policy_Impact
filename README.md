# RBI Monetary Policy Impact Analysis

An end-to-end quantitative research and machine learning project analyzing how **Reserve Bank of India (RBI) Monetary Policy decisions** impact Indian stock market indices (NIFTY 50, SENSEX, NIFTY Bank, NIFTY Metal, NIFTY PSU Bank, NIFTY Realty).

---

## 📌 Project Overview

This repository contains data analysis frameworks, machine learning models, and scenario simulation engines to answer key financial questions:
1. **Magnitude & Direction**: How do RBI rate cuts vs. rate hikes affect different stock market indices?
2. **Sector Sensitivity**: Which sectors (Banking, Metals, Realty, PSU Banks) demonstrate the highest sensitivity to policy shifts?
3. **Predictive Modeling**: Machine learning pipeline (XGBoost) with technical, momentum, volatility, and macro features to forecast index returns.
4. **Scenario Simulation Engine**: A two-channel prediction engine combining XGBoost market features with empirical macro conditional adjustments for policy scenario testing.

---

## 📊 Dataset & Technical Architecture

### Key Variables Analyzed
- **Policy Indicators**: Repo Rate, Repo Change (bps), CRR Change, Policy Stance (*Accommodative, Neutral, Tightening*).
- **Macro Indicators**: CPI Inflation, GDP Growth Rate.
- **Indices Tracked**:
  - `NIFTY50` & `SENSEX` (Broad Market)
  - `NIFTY_BANK` & `NIFTY_PSU_BANK` (Financial Sector)
  - `NIFTY_REALTY` & `NIFTY_METAL` (Interest Rate & Cyclical Sectors)

### Architecture Highlights
- **Exploratory Data Analysis (EDA)**: Correlation heatmaps, time-series regime plotting, and univariate distributions.
- **Event Study Methodology**: Calculation of Abnormal Returns (AR) and Cumulative Abnormal Returns (CAR) around policy announcement windows.
- **Regression & Causal Analysis**: Simple and Multiple Linear Regressions, Difference-in-Differences (DiD), and sector-by-sector sensitivity betas.
- **Machine Learning (XGBoost)**:
  - Feature engineering (lags, rolling volatility, RSI, MACD, Bollinger Bands, consecutive streaks).
  - Chronological time-series splitting to prevent data leakage.
  - Correlation filtering to eliminate redundant features.
  - Evaluation metrics: $R^2$, RMSE, MAE, Information Coefficient (IC), Directional Accuracy (DirAcc), and Sharpe Ratio.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed along with the required dependencies:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost joblib statsmodels
```

### Running the Analysis & Training Pipeline

Run the main pipeline script:

```bash
python RBI.py
```

This will:
1. Load and process daily market data.
2. Engineer technical, macro, and momentum features.
3. Train and tune XGBoost models for each target index using `TimeSeriesSplit`.
4. Generate performance evaluation reports and save visualizations to `plots/`.
5. Export trained models to `saved_models/`.
6. Run the scenario prediction engine.

---

## 📄 Documentation

For full details on the mathematical models, methodology phases, and statistical testing frameworks, refer to:
- [`Technical_Architecture_RBI_Impact_Analysis.txt`](./Technical_Architecture_RBI_Impact_Analysis.txt)

---

## 📈 Results & Visualizations

The pipeline automatically exports plots and summary metrics:
- **Actual vs. Predicted Returns**: Performance scatter plots.
- **Cumulative PnL**: Strategy returns vs. Long-only baseline.
- **Feature Importance**: Top technical and macro drivers per index.
- **Sector Sensitivity**: Comparative sensitivity to monetary policy moves.

---

## 🛡️ License

Distributed under the MIT License. See `LICENSE` for more information.
