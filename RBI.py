import warnings
warnings.filterwarnings("ignore")

import os, time
import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from scipy import stats
from scipy.spatial.distance import cdist

from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.metrics         import r2_score, mean_squared_error, accuracy_score

from xgboost import XGBRegressor

sns.set_theme(style="darkgrid", palette="muted")
np.random.seed(42)

print("✓  Imports complete")

DATA_PATH  = "Master_Daily_Market_Data.csv"
MODEL_DIR  = "saved_models"
PLOT_DIR   = "plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

INDICES = [
    "NIFTY50", "SENSEX", "NIFTY_BANK",
    "NIFTY_METAL", "NIFTY_PSU_BANK", "NIFTY_REALTY",
]
INDEX_LABELS = {
    "NIFTY50":        "NIFTY 50",
    "SENSEX":         "SENSEX",
    "NIFTY_BANK":     "NIFTY Bank",
    "NIFTY_METAL":    "NIFTY Metal",
    "NIFTY_PSU_BANK": "NIFTY PSU Bank",
    "NIFTY_REALTY":   "NIFTY Realty",
}
INDEX_COLORS = {
    "NIFTY50":        "#1f77b4",
    "SENSEX":         "#ff7f0e",
    "NIFTY_BANK":     "#2ca02c",
    "NIFTY_METAL":    "#d62728",
    "NIFTY_PSU_BANK": "#9467bd",
    "NIFTY_REALTY":   "#8c564b",
}

TRAIN_FRAC  = 0.85          # 85% train, 15% test
N_CV_SPLITS = 3
CV_GAP      = 1             # 1-day gap = prediction horizon

XGB_GRID = {
    "model__n_estimators":     [100, 200],
    "model__max_depth":        [3, 4],
    "model__learning_rate":    [0.05, 0.1],
    "model__subsample":        [0.8],
    "model__reg_alpha":        [0.0, 0.1],
}

# ── scenario prediction ────────────────────────────────────────────────────────
N_ANALOGUES = 30            # historical dates used for uncertainty bands
STANCE_ENC  = {"Accommodative": -1, "Neutral": 0, "Tightening": 1,
               "Calibrated Tightening": 1}

print("✓  Configuration set")


# ── SECTION 3 · DATA LOADING & FEATURE ENGINEERING ───────────────────────────

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    df.index.name = "date"
    print(f"   Loaded  {len(df):,} rows  ·  "
          f"{df.index[0].date()} → {df.index[-1].date()}")
    return df


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.shift(1).diff()
    gain  = delta.clip(lower=0).rolling(window, min_periods=window // 2).mean()
    loss  = (-delta.clip(upper=0)).rolling(window, min_periods=window // 2).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


def _bb_position(series: pd.Series, window: int = 20) -> pd.Series:
    p   = series.shift(1)
    sma = p.rolling(window, min_periods=window // 2).mean()
    std = p.rolling(window, min_periods=window // 2).std()
    return (p - sma) / (2 * std + 1e-9)


def _hl_range(df: pd.DataFrame, idx: str) -> pd.Series:
    return ((df[f"{idx}_High"] - df[f"{idx}_Low"])
            / (df[f"{idx}_Low"] + 1e-9)).shift(1)


def _streak(returns: pd.Series) -> pd.Series:
    s = np.zeros(len(returns))
    for i in range(1, len(returns)):
        s[i] = (max(s[i-1], 0) + 1) if returns.iloc[i] > 0 \
               else (min(s[i-1], 0) - 1)
    return pd.Series(s, index=returns.index).shift(1)


def engineer_features(raw: pd.DataFrame):
    """
    Build all features and one TARGET column per index.
    Every feature uses shift(≥1) — no lookahead / leakage.

    Returns
    -------
    df          : DataFrame with features + TARGET_<IDX> columns
    feat_cols   : list of feature column names
    target_cols : list of target column names (one per index)
    """
    df = raw.copy()

    # Encode policy stance
    df["policy_stance_enc"] = (
        df["Policy_Stance"]
        .map({"Accommodative": -1, "Neutral": 0,
              "Calibrated Tightening": 1, "Tightening": 1})
        .fillna(0)
    )
    df.drop(columns=["Policy_Stance"], inplace=True)

    # Forward-fill quarterly macro to daily
    for col in ["Inflation", "GDP_Growth", "Repo_Rate"]:
        df[col] = df[col].ffill()

    # Targets  —  next-day return for each index
    target_cols = []
    for idx in INDICES:
        tname = f"TARGET_{idx}"
        df[tname] = df[f"{idx}_Return_1D"].shift(-1)
        target_cols.append(tname)

    r50 = raw["NIFTY50_Return_1D"]

    # Drop raw OHLCV (replaced by engineered features below)
    drop_ohlcv = [f"{idx}_{c}" for idx in INDICES
                  for c in ["Open", "High", "Low", "Close", "Volume"]]
    df.drop(columns=[c for c in drop_ohlcv if c in df.columns], inplace=True)

    # ── Lag returns (NIFTY50) ─────────────────────────────────────────────────
    for lag in [1, 2, 3, 5, 10, 21]:
        df[f"ret_lag{lag}"] = r50.shift(lag)

    # ── Momentum ──────────────────────────────────────────────────────────────
    for w in [3, 5, 10, 21, 63]:
        df[f"mom{w}d"] = r50.shift(1).rolling(w, min_periods=w // 2).sum()

    # ── Rolling statistics ─────────────────────────────────────────────────────
    for w in [5, 10, 21, 63]:
        s = r50.shift(1)
        df[f"roll_std_{w}d"]  = s.rolling(w, min_periods=w // 2).std()
        df[f"roll_skew_{w}d"] = s.rolling(w, min_periods=w // 2).skew()

    # ── Volatility regime ──────────────────────────────────────────────────────
    v5   = r50.shift(1).rolling(5,  min_periods=3).std()
    v21  = r50.shift(1).rolling(21, min_periods=10).std()
    v63  = r50.shift(1).rolling(63, min_periods=21).std()
    df["vol_ratio_5_21"]  = v5  / (v21 + 1e-9)
    df["vol_ratio_21_63"] = v21 / (v63 + 1e-9)
    df["realised_vol_21"] = v21 * np.sqrt(252)
    df["rv_zscore"] = (
        (v21 - v21.rolling(63, min_periods=21).mean())
        / (v21.rolling(63, min_periods=21).std() + 1e-9)
    )

    # ── Technical indicators ──────────────────────────────────────────────────
    close  = raw["NIFTY50_Close"]
    c_sh   = close.shift(1)
    ema12  = c_sh.ewm(span=12, adjust=False).mean()
    ema26  = c_sh.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    df["rsi_14"]      = _rsi(close, 14)
    df["rsi_7"]       = _rsi(close, 7)
    df["bb_pos_20"]   = _bb_position(close, 20)
    df["macd_hist"]   = macd - signal
    df["macd_signal"] = signal
    df["dist_52w_high"] = c_sh / c_sh.rolling(252, min_periods=63).max() - 1
    df["dist_52w_low"]  = c_sh / c_sh.rolling(252, min_periods=63).min() - 1
    df["drawdown_63d"]  = (
        (c_sh - c_sh.rolling(63, min_periods=20).max())
        / (c_sh.rolling(63, min_periods=20).max() + 1e-9)
    )

    # ── High-Low range (statistically significant IC ~0.06) ──────────────────
    for idx in INDICES:
        if f"{idx}_High" in raw.columns:
            df[f"hl_range_{idx}"] = _hl_range(raw, idx)

    # ── Consecutive up/down streak ────────────────────────────────────────────
    df["streak"] = _streak(r50)

    # ── Cross-index features ──────────────────────────────────────────────────
    rets_mat = pd.DataFrame(
        {idx: raw[f"{idx}_Return_1D"].shift(1)
         for idx in INDICES if f"{idx}_Return_1D" in raw.columns}
    )
    df["cross_idx_dispersion"] = rets_mat.std(axis=1)
    df["cross_idx_mean_ret"]   = rets_mat.mean(axis=1)

    for w in [5, 21]:
        df[f"vol_adj_ret_{w}d"] = (
            r50.shift(1)
            / (r50.shift(1).rolling(w, min_periods=w // 2).std() + 1e-9)
        )

    for idx in ["SENSEX", "NIFTY_BANK", "NIFTY_METAL",
                "NIFTY_PSU_BANK", "NIFTY_REALTY"]:
        col = f"{idx}_Return_1D"
        if col in raw.columns:
            df[f"spread_{idx}"] = raw[col].shift(1) - r50.shift(1)

    if "NIFTY_BANK_Return_1D" in raw.columns:
        df["corr_50_bank_21d"] = (
            r50.shift(1)
            .rolling(21, min_periods=10)
            .corr(raw["NIFTY_BANK_Return_1D"].shift(1))
        )

    # ── Macro features ────────────────────────────────────────────────────────
    df["repo_change_lag1"]   = raw["Repo_Change_bps"].shift(1)
    df["repo_rate_lag1"]     = df["Repo_Rate"].shift(1)
    df["is_policy_day_lag1"] = raw["Is_Policy_Day"].shift(1)
    df["inflation_lag1"]     = df["Inflation"].shift(1)
    df["gdp_lag1"]           = df["GDP_Growth"].shift(1)

    # ── Calendar ──────────────────────────────────────────────────────────────
    df["day_of_week"] = df.index.dayofweek
    df["month"]       = df.index.month
    df["ret_sq"]      = r50.shift(1) ** 2

    # Drop raw macro cols now captured as lags
    df.drop(
        columns=[c for c in ["Repo_Change_bps", "Repo_Rate", "Is_Policy_Day",
                              "Inflation", "GDP_Growth"] if c in df.columns],
        inplace=True,
    )

    # Drop NaN rows (head warm-up + last row whose target = NaN)
    before = len(df)
    df.dropna(subset=target_cols, inplace=True)
    df.dropna(inplace=True)
    print(f"   Dropped {before - len(df)} NaN rows  →  {len(df):,} usable rows")

    feat_cols = [c for c in df.columns if not c.startswith("TARGET_")]
    print(f"   Features before selection: {len(feat_cols)}")
    return df, feat_cols, target_cols


def remove_correlated_features(X_train: np.ndarray,
                                feat_cols: list,
                                threshold: float = 0.97) -> list:
    """
    Drop one of each feature pair whose |correlation| > threshold.
    Fit on training data only — no leakage.
    """
    corr  = pd.DataFrame(X_train, columns=feat_cols).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop  = {c for c in upper.columns if any(upper[c] > threshold)}
    keep  = [c for c in feat_cols if c not in drop]
    print(f"   Corr filter: {len(feat_cols)} → {len(keep)} features "
          f"(removed {len(feat_cols) - len(keep)} redundant)")
    return keep


print("✓  Feature engineering functions defined")


# ── SECTION 4 · TRAINING, EVALUATION & PLOTS ──────────────────────────────────

def build_xgb_pipeline(**params) -> Pipeline:
    defaults = dict(
        n_estimators=150, max_depth=3, learning_rate=0.05,
        subsample=0.8, reg_alpha=0.0,
        objective="reg:squarederror", tree_method="hist",
        random_state=42, n_jobs=-1, verbosity=0,
    )
    defaults.update(params)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  XGBRegressor(**defaults)),
    ])


def tune_and_train(X_tr, y_tr, name: str) -> Pipeline:
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS, gap=CV_GAP)
    gs   = GridSearchCV(
        build_xgb_pipeline(), XGB_GRID,
        cv=tscv, scoring="r2", n_jobs=2, refit=True, verbose=0,
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2   = r2_score(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    ic, ic_p = stats.spearmanr(y_true, y_pred)
    acc  = accuracy_score((y_true > 0).astype(int), (y_pred > 0).astype(int))
    signal = np.where(y_pred > 0, 1, -1)
    daily  = signal * y_true
    sharpe = daily.mean() / (daily.std() + 1e-9) * np.sqrt(252)
    return dict(R2=r2, RMSE=rmse, MAE=mae, IC=float(ic),
                DirAcc=acc, Sharpe=sharpe)


def run_training_pipeline(data_path: str = DATA_PATH):
    print("\n" + "=" * 62)
    print("  TRAINING PIPELINE")
    print("=" * 62)

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\n[1]  Loading data …")
    raw = load_data(data_path)

    # ── Feature engineering ───────────────────────────────────────────────────
    print("\n[2]  Engineering features …")
    df, feat_cols, target_cols = engineer_features(raw)

    # ── Chronological split ───────────────────────────────────────────────────
    print("\n[3]  Splitting data …")
    n    = len(df)
    i_tr = int(n * TRAIN_FRAC)
    train_df = df.iloc[:i_tr]
    test_df  = df.iloc[i_tr:]
    print(f"   Train : {train_df.index[0].date()} → "
          f"{train_df.index[-1].date()}  ({len(train_df):,} rows)")
    print(f"   Test  : {test_df.index[0].date()}  → "
          f"{test_df.index[-1].date()}  ({len(test_df):,} rows)")

    # ── Feature selection ─────────────────────────────────────────────────────
    print("\n[4]  Feature selection …")
    X_tr_raw = train_df[feat_cols].values
    sel_cols  = remove_correlated_features(X_tr_raw, feat_cols)
    sel_idx   = [feat_cols.index(c) for c in sel_cols]
    X_tr = train_df[feat_cols].values[:, sel_idx]
    X_te = test_df[feat_cols].values[:, sel_idx]

    # ── Train one model per index ─────────────────────────────────────────────
    print("\n[5]  Training & tuning one XGBoost model per index …")
    print(f"   {'Index':<22}  {'Best Params'}")
    print("   " + "-" * 70)

    models  = {}
    results = {}
    best_params_all = {}

    for idx, tcol in zip(INDICES, target_cols):
        y_tr = train_df[tcol].values
        y_te = test_df[tcol].values
        t0   = time.time()

        pipe, bparams = tune_and_train(X_tr, y_tr, idx)
        pipe.fit(X_tr, y_tr)           # refit on full train set

        y_pred = pipe.predict(X_te)
        m      = compute_metrics(y_te, y_pred)
        models[idx]         = pipe
        results[idx]        = {"metrics": m, "y_true": y_te, "y_pred": y_pred}
        best_params_all[idx] = bparams

        elapsed = time.time() - t0
        print(f"   {idx:<22}  {str(bparams):<55}  ({elapsed:.1f}s)")

    # ── Save models ───────────────────────────────────────────────────────────
    print("\n[6]  Saving models …")
    joblib.dump(models,   os.path.join(MODEL_DIR, "index_models.pkl"))
    joblib.dump(sel_idx,  os.path.join(MODEL_DIR, "sel_idx.pkl"))
    joblib.dump(feat_cols,os.path.join(MODEL_DIR, "feat_cols.pkl"))
    print(f"   Saved to  {MODEL_DIR}/")

    return models, sel_idx, feat_cols, sel_cols, results, df, train_df, test_df


def print_evaluation_report(results: dict):
    print("\n" + "=" * 78)
    print("  EVALUATION REPORT — TEST SET")
    print("=" * 78)
    hdr = (f"  {'Index':<22} {'R²':>7} {'RMSE':>9} {'MAE':>9} "
           f"{'IC':>7} {'DirAcc':>9} {'Sharpe':>8}")
    print(hdr)
    print("  " + "-" * 73)
    for idx in INDICES:
        m = results[idx]["metrics"]
        print(f"  {INDEX_LABELS[idx]:<22} {m['R2']:>7.4f} "
              f"{m['RMSE']:>9.6f} {m['MAE']:>9.6f} "
              f"{m['IC']:>7.4f} {m['DirAcc']:>8.2%} {m['Sharpe']:>8.3f}")

    print("\n  Goal check  (R² > 0  ·  DirAcc ≥ 60%  ·  IC > 0.1):")
    for idx in INDICES:
        m  = results[idx]["metrics"]
        r2 = "✓" if m["R2"]     > 0    else "✗"
        da = "✓" if m["DirAcc"] >= 0.60 else "~"
        ic = "✓" if m["IC"]     > 0.1   else "✗"
        print(f"    {INDEX_LABELS[idx]:<22}  R²>0 {r2}   "
              f"DirAcc≥60% {da}   IC>0.1 {ic}")
    print()


def plot_all_results(results: dict, train_df: pd.DataFrame,
                     test_df: pd.DataFrame):
    """
    Three-panel figure per index  (saved to plots/).
    Panel 1 — Actual vs Predicted scatter
    Panel 2 — Cumulative PnL (L/S signal vs Long-only)
    Panel 3 — Feature importance (top 20)
    """
    for idx in INDICES:
        res    = results[idx]
        y_true = res["y_true"]
        y_pred = res["y_pred"]
        color  = INDEX_COLORS[idx]
        label  = INDEX_LABELS[idx]
        m      = res["metrics"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        fig.suptitle(f"{label}  —  Test Set Results", fontsize=13,
                     fontweight="bold", y=1.01)

        # Panel 1 : scatter
        ax = axes[0]
        lim = max(np.abs(y_true).max(), np.abs(y_pred).max()) * 1.1
        ax.scatter(y_true, y_pred, alpha=0.3, s=10, color=color)
        ax.plot([-lim, lim], [-lim, lim], "r--", lw=1.4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(f"Actual vs Predicted\n"
                     f"R²={m['R2']:.4f}  IC={m['IC']:.4f}", fontsize=10)
        ax.set_xlabel("Actual return"); ax.set_ylabel("Predicted return")

        # Panel 2 : cumulative PnL
        ax = axes[1]
        signal = np.where(y_pred > 0, 1, -1)
        ax.plot(np.cumsum(signal * y_true), color=color, lw=2,
                label=f"L/S signal  (Sh={m['Sharpe']:.2f})")
        ax.plot(np.cumsum(y_true), "k--", lw=1.2, alpha=0.6,
                label="Long-only")
        ax.axhline(0, color="grey", lw=0.7, ls=":")
        ax.set_title(f"Cumulative PnL\nDirAcc={m['DirAcc']:.2%}", fontsize=10)
        ax.set_xlabel("Test-set trading day")
        ax.set_ylabel("Cumulative log-return")
        ax.legend(fontsize=8)

        # Panel 3 : feature importance (top 20)
        ax = axes[2]
        imp  = results[idx].get("model_imp")
        cols = results[idx].get("sel_cols")
        if imp is not None and cols is not None:
            top    = np.argsort(imp)[-20:]
            ax.barh([cols[i] for i in top], imp[top],
                    color=color, alpha=0.75)
            ax.set_title("Feature Importance (top 20)", fontsize=10)
            ax.set_xlabel("Importance score")
            ax.tick_params(axis="y", labelsize=7)
        else:
            ax.axis("off")

        plt.tight_layout()
        path = os.path.join(PLOT_DIR, f"{idx}_results.png")
        plt.savefig(path, dpi=140, bbox_inches="tight")
        plt.show()

    # ── Summary comparison bar chart ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = [INDEX_LABELS[i] for i in INDICES]
    colors = [INDEX_COLORS[i] for i in INDICES]

    for ax, metric, title, refval in [
        (axes[0], "R2",      "R²  (Test)",              0.0),
        (axes[1], "DirAcc",  "Directional Accuracy",    0.6),
        (axes[2], "IC",      "Information Coefficient", 0.1),
    ]:
        vals = [results[i]["metrics"][metric] for i in INDICES]
        if metric == "DirAcc":
            vals = [v * 100 for v in vals]
            refval *= 100
        bars = ax.bar(labels, vals, color=colors, alpha=0.85, edgecolor="white")
        ax.axhline(refval, color="red", lw=1.2, ls="--",
                   label=f"threshold = {refval}")
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.4)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + abs(max(vals)) * 0.015,
                    f"{v:.3f}", ha="center", fontsize=8)

    fig.suptitle("Per-Index Model Summary", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "summary_comparison.png")
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()
    print(f"✓  All plots saved to  {PLOT_DIR}/")


# ── RUN TRAINING ───────────────────────────────────────────────────────────────
(models, sel_idx, feat_cols,
 sel_cols, results, df,
 train_df, test_df) = run_training_pipeline(DATA_PATH)

# Attach feature importances to results for plotting
for idx in INDICES:
    pipe = models[idx]
    results[idx]["model_imp"] = pipe.named_steps["model"].feature_importances_
    results[idx]["sel_cols"]  = sel_cols

print_evaluation_report(results)
plot_all_results(results, train_df, test_df)



SCENARIO = {
    "repo_rate_change_bps":   50,          # 50 bps hike
    "inflation":               4.5,         # CPI at 4.5%
    "gdp_growth":              6.5,         # GDP growth 6.5%
    "policy_stance":          "Tightening",
    "is_policy_day":           1,
}

# ── Scenario prediction engine ────────────────────────────────────────────────

class ScenarioEngine:
    """
    Two-channel scenario prediction engine.

    Channel 1 — XGBoost market channel
        Features that XGBoost actually uses (momentum, vol, technicals, lags).
        Correctly maps scenario inputs to the surviving feature names after
        the correlation filter, and cascades changes into derived features.

    Channel 2 — Empirical macro channel
        For macro inputs (repo, inflation, GDP, policy stance) which XGBoost
        ignores (zero feature importance), we compute the historical
        conditional return delta:
            delta_idx = E[return | macro condition] − E[return unconditional]
        This delta is added to the XGBoost prediction to produce the final
        scenario forecast.
    """

    def __init__(self, df, feat_cols, sel_idx, models):
        self.df        = df
        self.feat_cols = feat_cols
        self.sel_idx   = sel_idx
        self.sel_cols  = [feat_cols[i] for i in sel_idx]
        self.models    = models
        self.latest    = df.iloc[-1]
        # Full-feature index map (used in _apply)
        self.imap      = {c: i for i, c in enumerate(feat_cols)}
        # Pre-compute empirical macro adjustments from training data
        self._build_macro_lookup()

    # ── Build empirical macro lookup ──────────────────────────────────────────
    def _build_macro_lookup(self):
        """
        For each macro condition, compute:
            conditional_mean(idx) - unconditional_mean(idx)
        over the training set.  These deltas are added to XGBoost predictions
        when the corresponding scenario key is specified.
        """
        i_tr  = int(len(self.df) * TRAIN_FRAC)
        train = self.df.iloc[:i_tr].copy()

        self._macro_deltas     = {}   # {idx: {condition_key: delta}}
        self._unconditional    = {}   # {idx: unconditional_mean}

        for idx in INDICES:
            tcol = f"TARGET_{idx}"
            if tcol not in train.columns:
                continue
            y = train[tcol].dropna()
            unc = float(y.mean())
            self._unconditional[idx] = unc
            d = {}

            # ── Repo rate change conditions ───────────────────────────────────
            rc = train.get("repo_change_lag1", pd.Series(0, index=train.index))
            hike_days   = train.index[rc > 0]
            cut_days    = train.index[rc < 0]
            hold_days   = train.index[rc == 0]
            d["repo_hike_per25bps"] = (
                float(train.loc[train.index.isin(hike_days),  tcol].mean() - unc)
                if len(hike_days) > 0 else 0.0
            )
            d["repo_cut_per25bps"]  = (
                float(train.loc[train.index.isin(cut_days),   tcol].mean() - unc)
                if len(cut_days)  > 0 else 0.0
            )
            d["repo_hold_delta"]    = (
                float(train.loc[train.index.isin(hold_days),  tcol].mean() - unc)
                if len(hold_days) > 0 else 0.0
            )

            # ── Policy day ────────────────────────────────────────────────────
            pol = train.get("is_policy_day_lag1", pd.Series(0, index=train.index))
            pol_days = train.index[pol == 1]
            d["policy_day_delta"] = (
                float(train.loc[train.index.isin(pol_days), tcol].mean() - unc)
                if len(pol_days) > 0 else 0.0
            )

            # ── Inflation regime ──────────────────────────────────────────────
            if "inflation_lag1" in train.columns:
                infl = train["inflation_lag1"]
                hi_inf = train.index[infl > 5.0]
                lo_inf = train.index[infl < 3.0]
                md_inf = train.index[(infl >= 3.0) & (infl <= 5.0)]
                d["high_inflation_delta"]   = float(train.loc[train.index.isin(hi_inf), tcol].mean() - unc) if len(hi_inf) > 0 else 0.0
                d["low_inflation_delta"]    = float(train.loc[train.index.isin(lo_inf), tcol].mean() - unc) if len(lo_inf) > 0 else 0.0
                d["medium_inflation_delta"] = float(train.loc[train.index.isin(md_inf), tcol].mean() - unc) if len(md_inf) > 0 else 0.0

            # ── GDP regime ────────────────────────────────────────────────────
            if "gdp_lag1" in train.columns:
                gdp  = train["gdp_lag1"]
                hi_g = train.index[gdp > 7.5]
                lo_g = train.index[gdp < 5.0]
                d["high_gdp_delta"] = float(train.loc[train.index.isin(hi_g), tcol].mean() - unc) if len(hi_g) > 0 else 0.0
                d["low_gdp_delta"]  = float(train.loc[train.index.isin(lo_g), tcol].mean() - unc) if len(lo_g) > 0 else 0.0

            # ── Policy stance ─────────────────────────────────────────────────
            if "policy_stance_enc" in train.columns:
                st = train["policy_stance_enc"]
                tight = train.index[st == 1]
                accom = train.index[st == -1]
                d["tightening_delta"]    = float(train.loc[train.index.isin(tight), tcol].mean() - unc) if len(tight) > 0 else 0.0
                d["accommodative_delta"] = float(train.loc[train.index.isin(accom), tcol].mean() - unc) if len(accom) > 0 else 0.0

            self._macro_deltas[idx] = d

        print("[scenario] Empirical macro lookup built from training data.")
        for idx in INDICES:
            d = self._macro_deltas.get(idx, {})
            print(f"  {INDEX_LABELS[idx]:<22}: "
                  f"repo_hike={d.get('repo_hike_per25bps',0)*100:+.4f}%  "
                  f"policy_day={d.get('policy_day_delta',0)*100:+.4f}%  "
                  f"hi_infl={d.get('high_inflation_delta',0)*100:+.4f}%  "
                  f"hi_gdp={d.get('high_gdp_delta',0)*100:+.4f}%")

    # ── Baseline feature vector ───────────────────────────────────────────────
    def _baseline_vector(self) -> np.ndarray:
        row = self.latest
        return np.array([
            float(row[c]) if (c in row.index and pd.notna(row[c])) else 0.0
            for c in self.feat_cols
        ])

    # ── Market channel: apply overrides to the XGBoost feature vector ─────────
    def _apply_market(self, vec: np.ndarray, sc: dict) -> np.ndarray:
        """
        Set the features XGBoost actually uses.
        Key fix: maps to CORRECT surviving feature names (e.g. NIFTY50_Lag1_Return
        instead of ret_lag1, which was dropped by the correlation filter).
        """
        def _set(key, val):
            if key in self.imap:
                vec[self.imap[key]] = val

        # ── Recent NIFTY50 return ─────────────────────────────────────────────
        if "nifty50_recent_return" in sc:
            ret = float(sc["nifty50_recent_return"])

            # NIFTY50_Lag1_Return is the correct surviving name for the lag-1 return.
            # (ret_lag1 was dropped by the correlation filter because it is
            #  perfectly correlated with NIFTY50_Lag1_Return from raw data.)
            _set("NIFTY50_Lag1_Return", ret)
            _set("NIFTY50_Return_1D",   ret)   # also update today's return col

            # Old lag-1 becomes new lag-2 (cascade the shift)
            old_lag1 = float(self.latest.get("NIFTY50_Lag1_Return",
                             self.latest.get("ret_lag1", 0.0)))
            _set("ret_lag2", old_lag1)

            # Update momentum features: new_mom = old_mom - old_lag1 + new_ret
            delta = ret - old_lag1
            for mom_col in ["mom3d", "mom5d", "mom10d", "mom21d", "mom63d"]:
                if mom_col in self.imap:
                    vec[self.imap[mom_col]] = float(
                        self.latest.get(mom_col, 0.0)) + delta

            # Update vol-adjusted return (ret / rolling_std)
            vol5  = float(self.latest.get("roll_std_5d",  1e-6))
            vol21 = float(self.latest.get("roll_std_21d", 1e-6))
            _set("vol_adj_ret_5d",  ret / (vol5  + 1e-9))
            _set("vol_adj_ret_21d", ret / (vol21 + 1e-9))

            # Update squared return (used as variance proxy)
            _set("ret_sq", ret ** 2)

            # Update consecutive streak
            old_streak = float(self.latest.get("streak", 0.0))
            new_streak = (max(old_streak, 0) + 1) if ret > 0 else (min(old_streak, 0) - 1)
            _set("streak", new_streak)

            # Update cross-index dispersion (approximate: keep other indices at
            # their latest values, only NIFTY50 changes)
            # (dispersion changes marginally; we leave it as the baseline)

        # ── Volatility shock ──────────────────────────────────────────────────
        if "volatility_shock" in sc:
            f = float(sc["volatility_shock"])
            for c in self.feat_cols:
                if any(kw in c.lower() for kw in
                       ["roll_std", "vol_ratio", "hl_range", "realised_vol",
                        "rv_zscore", "vol_adj"]):
                    if c in self.imap:
                        vec[self.imap[c]] = float(
                            self.latest.get(c, 0.0)) * f

        # ── Market trend: override all momentum / lag features ────────────────
        if "market_trend" in sc:
            trend_ret = {"rally": +0.012, "selloff": -0.012,
                         "sideways": 0.0}.get(sc["market_trend"], 0.0)
            for c in self.feat_cols:
                # Set all lag and momentum features to trend-consistent values
                if c.startswith("mom"):
                    window = int(c.replace("mom","").replace("d","")) if c[3:-1].isdigit() else 5
                    _set(c, trend_ret * window)
                elif c.startswith("ret_lag"):
                    _set(c, trend_ret)
                elif c in ("NIFTY50_Lag1_Return", "NIFTY50_Return_1D"):
                    _set(c, trend_ret)

        return vec

    # ── Macro channel: empirical conditional return adjustment ─────────────────
    def _macro_adjustment(self, scenario: dict, idx: str) -> float:
        """
        Compute the empirical macro adjustment delta for this scenario and index.
        Returns a value in the same units as next-day log-return.
        """
        d   = self._macro_deltas.get(idx, {})
        adj = 0.0

        # Repo rate change
        if "repo_rate_change_bps" in scenario:
            bps = float(scenario["repo_rate_change_bps"])
            if bps > 0:
                # Scale by number of 25-bps units (50 bps = 2× the 25-bps delta)
                adj += d.get("repo_hike_per25bps", 0.0) * (bps / 25.0)
            elif bps < 0:
                adj += d.get("repo_cut_per25bps",  0.0) * (abs(bps) / 25.0)
            else:
                adj += d.get("repo_hold_delta", 0.0)

        # Policy announcement day
        if scenario.get("is_policy_day", 0) == 1:
            adj += d.get("policy_day_delta", 0.0)

        # Inflation regime shift
        if "inflation" in scenario:
            scenario_infl = float(scenario["inflation"])
            current_infl  = float(self.latest.get("inflation_lag1", 3.5))
            if scenario_infl > 5.0 and current_infl <= 5.0:
                adj += d.get("high_inflation_delta", 0.0)
            elif scenario_infl < 3.0 and current_infl >= 3.0:
                adj += d.get("low_inflation_delta",  0.0)
            elif 3.0 <= scenario_infl <= 5.0 and (current_infl > 5.0 or current_infl < 3.0):
                adj += d.get("medium_inflation_delta", 0.0)

        # GDP regime shift
        if "gdp_growth" in scenario:
            scenario_gdp = float(scenario["gdp_growth"])
            current_gdp  = float(self.latest.get("gdp_lag1", 7.0))
            if scenario_gdp > 7.5 and current_gdp <= 7.5:
                adj += d.get("high_gdp_delta", 0.0)
            elif scenario_gdp < 5.0 and current_gdp >= 5.0:
                adj += d.get("low_gdp_delta",  0.0)

        # Policy stance shift
        if "policy_stance" in scenario:
            stance = scenario["policy_stance"]
            current_stance = float(self.latest.get("policy_stance_enc", 0.0))
            if stance == "Tightening" and current_stance < 1:
                adj += d.get("tightening_delta",    0.0)
            elif stance == "Accommodative" and current_stance > -1:
                adj += d.get("accommodative_delta", 0.0)

        return adj

    # ── Historical analogue matching ──────────────────────────────────────────
    def _analogue_stats(self, X_scene: np.ndarray, idx: str) -> dict:
        X_hist   = self.df[self.feat_cols].values[:, self.sel_idx]
        kws      = ["repo", "inflation", "gdp", "policy", "vol", "hl_range",
                    "streak", "dispersion", "rsi", "bb_pos", "drawdown",
                    "Return", "Lag1", "mom"]
        sel_name = [self.feat_cols[i] for i in self.sel_idx]
        mask     = np.array([any(k.lower() in f.lower() for k in kws)
                              for f in sel_name])
        if mask.sum() == 0:
            mask = np.ones(len(sel_name), dtype=bool)

        Xh = X_hist[:, mask]
        Xs = X_scene[:, mask]
        mu = Xh.mean(0); sg = Xh.std(0) + 1e-9
        dists = cdist((Xs - mu) / sg, (Xh - mu) / sg, "euclidean").flatten()
        dists[-1] = np.inf
        top  = np.argsort(dists)[:N_ANALOGUES]
        tcol = f"TARGET_{idx}"
        if tcol not in self.df.columns:
            return {}
        ar = self.df.iloc[top][tcol].values
        return dict(
            mean   = float(np.mean(ar)),
            std    = float(np.std(ar)),
            p5     = float(np.percentile(ar,  5)),
            p25    = float(np.percentile(ar, 25)),
            p75    = float(np.percentile(ar, 75)),
            p95    = float(np.percentile(ar, 95)),
            up_pct = float(np.mean(ar > 0)),
            dates  = [str(self.df.index[i].date()) for i in top[:5]],
        )

    # ── Main predict ──────────────────────────────────────────────────────────
    def predict(self, scenario: dict) -> dict:
        """
        Predict next-day returns for all indices under the given scenario.

        Prediction = XGBoost(market features) + empirical macro adjustment

        The XGBoost component responds to: nifty50_recent_return,
        volatility_shock, market_trend (and all derived momentum/technical
        features that cascade from these).

        The macro adjustment responds to: repo_rate_change_bps, inflation,
        gdp_growth, policy_stance, is_policy_day — via historical conditional
        return deltas from the training set.
        """
        # Build market-adjusted feature vector
        vec     = self._baseline_vector()
        vec     = self._apply_market(vec, scenario)
        X_scene = vec[self.sel_idx].reshape(1, -1)

        predictions = {}
        analogues   = {}
        breakdown   = {}

        for idx, model in self.models.items():
            ml_pred    = float(model.predict(X_scene)[0])
            macro_adj  = self._macro_adjustment(scenario, idx)
            final_pred = ml_pred + macro_adj

            predictions[idx] = final_pred
            analogues[idx]   = self._analogue_stats(X_scene, idx)
            breakdown[idx]   = {"ml": ml_pred, "macro_adj": macro_adj}

        return {
            "scenario":      scenario,
            "baseline_date": str(self.df.index[-1].date()),
            "predictions":   predictions,
            "analogues":     analogues,
            "breakdown":     breakdown,
        }

    # ── Sensitivity analysis ──────────────────────────────────────────────────
    def sensitivity(self, scenario: dict) -> pd.DataFrame:
        """
        Central finite-difference sensitivity: for each knob, compute
        impact on each index's prediction from a ±1 perturbation.
        Shows which inputs move predictions and by how much.
        """
        perturbations = {
            "repo_rate_change_bps":  25,     # ±25 bps
            "inflation":              1.0,    # ±1 %
            "gdp_growth":             1.0,    # ±1 %
            "nifty50_recent_return":  0.01,   # ±1%
            "volatility_shock":       0.5,    # ±50% vol
            "is_policy_day":          1,
        }
        base_preds = self.predict(scenario)["predictions"]
        rows = []
        for knob, delta in perturbations.items():
            cur  = scenario.get(knob, 0)
            p_up = self.predict({**scenario, knob: cur + delta})["predictions"]
            p_dn = self.predict({**scenario, knob: cur - delta})["predictions"]
            row  = {"knob": knob, "perturbation": f"±{delta}"}
            for idx in INDICES:
                impact = (p_up[idx] - p_dn[idx]) / 2 * 100
                row[INDEX_LABELS[idx]] = round(impact, 4)
            rows.append(row)
        return pd.DataFrame(rows).set_index("knob")


def print_scenario_result(result: dict, scenario_name: str = "Custom Scenario"):
    sc        = result["scenario"]
    pred      = result["predictions"]
    ana       = result["analogues"]
    breakdown = result.get("breakdown", {})
    W         = 80

    print("\n" + "=" * W)
    print(f"  {scenario_name.upper()}")
    print(f"  Baseline date : {result['baseline_date']}")
    print("=" * W)

    print("\n  Scenario inputs:")
    for k, v in sc.items():
        print(f"    {k:<30} = {v}")

    print(f"\n  Prediction breakdown (ML model + macro empirical adjustment):")
    print(f"  {'Index':<22} {'ML pred':>10} {'Macro adj':>10} {'TOTAL':>10}")
    print("  " + "-" * 56)
    for idx in INDICES:
        ml  = breakdown.get(idx, {}).get("ml",        0.0) * 100
        mac = breakdown.get(idx, {}).get("macro_adj",  0.0) * 100
        tot = pred[idx] * 100
        flag = "▲" if tot >= 0 else "▼"
        print(f"  {flag} {INDEX_LABELS[idx]:<20} {ml:>+9.3f}% {mac:>+9.3f}% {tot:>+9.3f}%")

    print(f"\n  Full results with historical analogue bands:")
    print(f"  {'Index':<22} {'Predict':>8} {'Hist.μ':>8} "
          f"{'P5':>7} {'P25':>7} {'P75':>7} {'P95':>7} {'P(up)':>7}")
    print("  " + "-" * (W - 2))
    for idx in INDICES:
        p   = pred[idx] * 100
        a   = ana.get(idx, {})
        hm  = a.get("mean",   0) * 100
        p5  = a.get("p5",     0) * 100
        p25 = a.get("p25",    0) * 100
        p75 = a.get("p75",    0) * 100
        p95 = a.get("p95",    0) * 100
        up  = a.get("up_pct", 0.5) * 100
        flag = "▲" if p >= 0 else "▼"
        print(f"  {flag} {INDEX_LABELS[idx]:<20} {p:>+7.3f}% {hm:>+7.3f}% "
              f"{p5:>+6.3f}% {p25:>+6.3f}% {p75:>+6.3f}% {p95:>+6.3f}% {up:>6.0f}%")

    top5 = ana.get("NIFTY50", {}).get("dates", [])
    if top5:
        print(f"\n  Top-5 analogous historical dates (NIFTY50):")
        for d in top5:
            print(f"    {d}")
    print()


def plot_scenario_result(result: dict, scenario_name: str = "Scenario"):
    pred      = result["predictions"]
    ana       = result["analogues"]
    breakdown = result.get("breakdown", {})

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f"Scenario: {scenario_name}", fontsize=13,
                 fontweight="bold", y=1.01)
    labels = [INDEX_LABELS[i] for i in INDICES]
    colors = [INDEX_COLORS[i] for i in INDICES]

    # Panel 1 : Stacked bar — ML prediction + macro adjustment
    ax = axes[0]
    ml_vals    = [breakdown.get(i, {}).get("ml",        0.0) * 100 for i in INDICES]
    macro_vals = [breakdown.get(i, {}).get("macro_adj",  0.0) * 100 for i in INDICES]
    x = np.arange(len(INDICES))
    w = 0.5
    bars1 = ax.bar(x, ml_vals,    w, label="ML model",     color=colors, alpha=0.75, edgecolor="white")
    bars2 = ax.bar(x, macro_vals, w, bottom=ml_vals,       label="Macro adj.", color="dimgray", alpha=0.55, edgecolor="white")
    ax.axhline(0, color="black", lw=0.9, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    for i, (ml, mac) in enumerate(zip(ml_vals, macro_vals)):
        tot = ml + mac
        ax.text(i, tot + (0.01 if tot >= 0 else -0.03), f"{tot:+.3f}%",
                ha="center", fontsize=8, fontweight="bold")
    ax.set_title("Predicted return\n(ML model + macro adjustment)", fontsize=10)
    ax.set_ylabel("Predicted return (%)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.4)

    # Panel 2 : Analogue uncertainty bands
    ax = axes[1]
    for i, (idx, col) in enumerate(zip(INDICES, colors)):
        a = ana.get(idx, {})
        if not a: continue
        ax.barh(i, (a["p75"]-a["p25"])*100, left=a["p25"]*100, height=0.45, color=col, alpha=0.3)
        ax.plot([a["p5"]*100, a["p95"]*100], [i,i], color=col, lw=2.5, solid_capstyle="round")
        ax.plot(a["mean"]*100, i, "o", color=col, ms=7, zorder=5)
        ax.plot(pred[idx]*100, i, "D", color="black", ms=5, zorder=6)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    ax.set_yticks(range(len(INDICES))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Return (%)"); ax.grid(axis="x", alpha=0.4)
    ax.set_title("Analogue uncertainty bands\n(◆=scenario pred  ●=hist.avg  IQR+P5-P95)", fontsize=10)

    # Panel 3 : P(up) from analogues
    ax = axes[2]
    up_pcts = [ana.get(i, {}).get("up_pct", 0.5)*100 for i in INDICES]
    bar_c   = ["#27ae60" if p>=55 else "#e74c3c" if p<45 else "#f39c12" for p in up_pcts]
    hb = ax.barh(labels, up_pcts, color=bar_c, alpha=0.85, edgecolor="white")
    ax.axvline(50, color="black", lw=1.1, ls="--")
    for bar, v in zip(hb, up_pcts):
        ax.text(v+0.5, bar.get_y()+bar.get_height()/2, f"{v:.0f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 105); ax.set_xlabel("P(positive return) from analogues (%)")
    ax.set_title("Upside probability\n(historical analogues)", fontsize=10)
    ax.tick_params(axis="y", labelsize=8); ax.grid(axis="x", alpha=0.4)

    plt.tight_layout()
    safe = "".join(c if c.isalnum() or c in "- " else "_" for c in scenario_name)
    path = os.path.join(PLOT_DIR, f"scenario_{safe[:40].replace(' ', '_')}.png")
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()


# ── Run the prediction ─────────────────────────────────────────────────────────
engine = ScenarioEngine(df, feat_cols, sel_idx, models)
result = engine.predict(SCENARIO)

print_scenario_result(result, scenario_name="Repo +50 bps Hike")
plot_scenario_result(result,  scenario_name="Repo +50 bps Hike")

# Sensitivity analysis
print("\n" + "=" * 70)
print("  SENSITIVITY ANALYSIS")
print("  Impact (%) on each index's predicted return per ±1 perturbation")
print("=" * 70)
sens_df = engine.sensitivity(SCENARIO)
print()
print(sens_df.to_string())
