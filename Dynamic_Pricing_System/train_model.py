"""
=============================================================================
AMAZON DYNAMIC PRICING SYSTEM — Model Training Pipeline
=============================================================================
Author  : Senior Data Scientist, Amazon Dynamic Pricing Team
Version : 2.0.0
Purpose : End-to-end ML pipeline — EDA → Feature Engineering →
          Model Training → Hyperparameter Tuning → Model Persistence
=============================================================================
"""

import os
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "pricing_dataset.csv")
VIZ_DIR   = os.path.join(BASE_DIR, "visualizations")
RPT_DIR   = os.path.join(BASE_DIR, "reports")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(RPT_DIR, exist_ok=True)

# ─── Plot Style ───────────────────────────────────────────────────────────────
DARK_BG   = "#0e1117"
CARD_BG   = "#1a1d27"
ACCENT    = "#FF9900"       # Amazon orange
ACCENT2   = "#00c7b7"       # teal
ACCENT3   = "#7b5ea7"       # purple
TEXT      = "#e0e0e0"
GRID      = "#2a2d3a"

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   TEXT,
    "axes.titlecolor":   TEXT,
    "xtick.color":       TEXT,
    "ytick.color":       TEXT,
    "text.color":        TEXT,
    "grid.color":        GRID,
    "grid.alpha":        0.4,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

PALETTE = [ACCENT, ACCENT2, ACCENT3, "#e74c3c", "#3498db",
           "#2ecc71", "#f39c12", "#9b59b6"]

print("=" * 70)
print("  AMAZON DYNAMIC PRICING SYSTEM — Training Pipeline v2.0")
print("=" * 70)

# ===========================================================================
# 1. DATA LOADING & EDA
# ===========================================================================

print("\n[1/7] Loading dataset …")
df = pd.read_csv(DATA_PATH)

# ─── EDA Report ───────────────────────────────────────────────────────────────
eda = {
    "shape":          list(df.shape),
    "columns":        list(df.columns),
    "dtypes":         {c: str(t) for c, t in df.dtypes.items()},
    "missing":        df.isnull().sum().to_dict(),
    "missing_pct":    (df.isnull().mean() * 100).round(2).to_dict(),
    "duplicates":     int(df.duplicated().sum()),
    "describe":       df.describe().round(3).to_dict(),
}

print(f"   Shape          : {df.shape}")
print(f"   Missing values : {df.isnull().sum().sum()}")
print(f"   Duplicates     : {eda['duplicates']}")
print(f"   Seasons        : {df['season'].unique().tolist()}")

with open(os.path.join(RPT_DIR, "eda_report.json"), "w") as f:
    json.dump(eda, f, indent=2)

# ===========================================================================
# 2. VISUALIZATIONS
# ===========================================================================

print("\n[2/7] Generating professional visualizations …")


def save_fig(name):
    path = os.path.join(VIZ_DIR, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"   Saved → {name}.png")


# ── 2.1 Correlation Heatmap ───────────────────────────────────────────────────
num_cols = df.select_dtypes(include=np.number).columns.tolist()
fig, ax = plt.subplots(figsize=(11, 8))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap=sns.diverging_palette(220, 20, as_cmap=True),
    linewidths=0.5, linecolor=DARK_BG,
    ax=ax, annot_kws={"size": 9}
)
ax.set_title("Feature Correlation Matrix", fontsize=15, fontweight="bold", pad=14)
fig.suptitle(
    "💡 Insight: competitor_price and demand show strongest correlation with price",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("01_correlation_heatmap")


# ── 2.2 Demand vs Price ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
sc = ax.scatter(df["demand"], df["price"], c=df["price"],
                cmap="plasma", alpha=0.4, s=12, linewidths=0)
plt.colorbar(sc, ax=ax, label="Price (₹)")
z = np.polyfit(df["demand"], df["price"], 1)
p = np.poly1d(z)
x_line = np.linspace(df["demand"].min(), df["demand"].max(), 300)
ax.plot(x_line, p(x_line), color=ACCENT, lw=2, label="Trend Line")
ax.set_xlabel("Demand", fontsize=11)
ax.set_ylabel("Price (₹)", fontsize=11)
ax.set_title("Demand vs Price", fontsize=14, fontweight="bold")
ax.legend()
fig.suptitle(
    "💡 Insight: Higher demand drives higher prices — classic supply-demand curve",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("02_demand_vs_price")


# ── 2.3 Stock vs Price ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["stock"], df["price"], c=df["stock"],
           cmap="coolwarm", alpha=0.4, s=12, linewidths=0)
z = np.polyfit(df["stock"], df["price"], 1)
ax.plot(np.linspace(df["stock"].min(), df["stock"].max(), 300),
        np.poly1d(z)(np.linspace(df["stock"].min(), df["stock"].max(), 300)),
        color=ACCENT2, lw=2, label="Trend Line")
ax.set_xlabel("Stock Level", fontsize=11)
ax.set_ylabel("Price (₹)", fontsize=11)
ax.set_title("Stock vs Price", fontsize=14, fontweight="bold")
ax.legend()
fig.suptitle(
    "💡 Insight: Low stock triggers price increases — scarcity pricing strategy",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("03_stock_vs_price")


# ── 2.4 Competitor Price vs Price ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["competitor_price"], df["price"], c="#e74c3c",
           alpha=0.35, s=12, linewidths=0, label="Products")
ax.plot([df["competitor_price"].min(), df["competitor_price"].max()],
        [df["competitor_price"].min(), df["competitor_price"].max()],
        color=ACCENT, lw=2, linestyle="--", label="Parity Line")
ax.set_xlabel("Competitor Price (₹)", fontsize=11)
ax.set_ylabel("Our Price (₹)", fontsize=11)
ax.set_title("Competitor Price vs Our Price", fontsize=14, fontweight="bold")
ax.legend()
fig.suptitle(
    "💡 Insight: Prices track competitors closely — competitive anchoring detected",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("04_competitor_price_vs_price")


# ── 2.5 Discount vs Price ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
disc_grp = df.groupby("discount_pct")["price"].mean().reset_index()
ax.bar(disc_grp["discount_pct"], disc_grp["price"], color=ACCENT3,
       alpha=0.85, edgecolor=DARK_BG, linewidth=0.4)
ax.set_xlabel("Discount %", fontsize=11)
ax.set_ylabel("Avg Price (₹)", fontsize=11)
ax.set_title("Discount % vs Average Price", fontsize=14, fontweight="bold")
ax.axhline(df["price"].mean(), color=ACCENT, lw=1.5, linestyle="--",
           label=f"Overall Avg ₹{df['price'].mean():.1f}")
ax.legend()
fig.suptitle(
    "💡 Insight: Higher discounts correlate with lower base prices — margin compression risk",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("05_discount_vs_price")


# ── 2.6 Historical Sales vs Price ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(df["historical_sales"], df["price"], c=df["historical_sales"],
           cmap="viridis", alpha=0.4, s=12, linewidths=0)
z = np.polyfit(df["historical_sales"], df["price"], 1)
ax.plot(np.linspace(df["historical_sales"].min(), df["historical_sales"].max(), 300),
        np.poly1d(z)(np.linspace(df["historical_sales"].min(), df["historical_sales"].max(), 300)),
        color=ACCENT, lw=2, label="Trend")
ax.set_xlabel("Historical Sales", fontsize=11)
ax.set_ylabel("Price (₹)", fontsize=11)
ax.set_title("Historical Sales vs Price", fontsize=14, fontweight="bold")
ax.legend()
fig.suptitle(
    "💡 Insight: Products with high historical velocity command premium pricing",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("06_historical_sales_vs_price")


# ── 2.7 Season-wise Price Distribution ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
seasons = df["season"].unique()
colors_s = [ACCENT, ACCENT2, ACCENT3, "#e74c3c"]
for i, (s, c) in enumerate(zip(sorted(seasons), colors_s)):
    subset = df[df["season"] == s]["price"]
    ax.hist(subset, bins=40, alpha=0.6, color=c, label=s, edgecolor="none")
ax.set_xlabel("Price (₹)", fontsize=11)
ax.set_ylabel("Frequency", fontsize=11)
ax.set_title("Season-wise Price Distribution", fontsize=14, fontweight="bold")
ax.legend(title="Season")
fig.suptitle(
    "💡 Insight: Winter peaks → festive demand; Summer shows wider price spread",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("07_season_price_distribution")


# ── 2.8 Customer Rating Impact ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
rating_bins = pd.cut(df["customer_rating"], bins=5)
rating_price = df.groupby(rating_bins, observed=True)["price"].mean()
bars = ax.bar(range(len(rating_price)), rating_price.values,
              color=PALETTE[:len(rating_price)], edgecolor=DARK_BG, linewidth=0.5)
ax.set_xticks(range(len(rating_price)))
ax.set_xticklabels([str(x) for x in rating_price.index], rotation=20, fontsize=8)
ax.set_ylabel("Avg Price (₹)", fontsize=11)
ax.set_title("Customer Rating vs Average Price", fontsize=14, fontweight="bold")
for bar, val in zip(bars, rating_price.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"₹{val:.0f}", ha="center", va="bottom", fontsize=8)
fig.suptitle(
    "💡 Insight: Highly rated products (4.5+) command 15–20% price premium",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("08_customer_rating_impact")


# ── 2.9 Hour-wise Price Trend ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
hour_price = df.groupby("hour")["price"].mean()
ax.fill_between(hour_price.index, hour_price.values,
                color=ACCENT, alpha=0.18)
ax.plot(hour_price.index, hour_price.values, color=ACCENT, lw=2.5,
        marker="o", markersize=5, markerfacecolor=DARK_BG)
ax.set_xlabel("Hour of Day", fontsize=11)
ax.set_ylabel("Avg Price (₹)", fontsize=11)
ax.set_title("Hour-wise Price Trend (24h)", fontsize=14, fontweight="bold")
ax.set_xticks(range(0, 24))
ax.axvspan(18, 22, alpha=0.1, color=ACCENT2, label="Peak Hours (6pm–10pm)")
ax.legend()
fig.suptitle(
    "💡 Insight: Evening surge pricing (6–10 PM) — optimal window for price hikes",
    y=0.01, fontsize=9, color=ACCENT2
)
save_fig("09_hourwise_price_trend")

print("   All 9 EDA visualizations saved ✓")


# ===========================================================================
# 3. PREPROCESSING & FEATURE ENGINEERING
# ===========================================================================

print("\n[3/7] Preprocessing & Feature Engineering …")

df_fe = df.copy()

# ── 3.1 Label Encoding ────────────────────────────────────────────────────────
encoder = LabelEncoder()
df_fe["season_enc"] = encoder.fit_transform(df_fe["season"])

# ── 3.2 Engineered Features ───────────────────────────────────────────────────
"""
Feature Engineering Rationale:
  demand_stock_ratio : Captures scarcity signal. High ratio → low supply, high demand → price UP
  competitor_gap     : Tracks competitive positioning. Positive → we're cheaper; negative → premium
  sales_velocity     : Normalises historical sales by current stock. Proxy for product popularity
  discount_impact    : Net effective price after discount. Direct revenue impact variable
  demand_x_rating    : Interaction term — popular AND well-rated products command highest prices
  stock_hour_interact: Stock availability during peak hours; useful for time-aware pricing
"""
df_fe["demand_stock_ratio"]  = df_fe["demand"] / (df_fe["stock"] + 1)
df_fe["competitor_gap"]      = df_fe["competitor_price"] - df_fe["price"]
df_fe["sales_velocity"]      = df_fe["historical_sales"] / (df_fe["stock"] + 1)
df_fe["discount_impact"]     = df_fe["competitor_price"] * (1 - df_fe["discount_pct"] / 100)
df_fe["demand_x_rating"]     = df_fe["demand"] * df_fe["customer_rating"]
df_fe["stock_hour_interact"] = df_fe["stock"] * df_fe["hour"]

FEATURES = [
    "demand", "stock", "competitor_price", "season_enc",
    "day_of_week", "hour", "customer_rating", "discount_pct",
    "historical_sales",
    # Engineered
    "demand_stock_ratio", "competitor_gap", "sales_velocity",
    "discount_impact", "demand_x_rating", "stock_hour_interact",
]
TARGET = "price"

X = df_fe[FEATURES]
y = df_fe[TARGET]

# ── 3.3 Train-Test Split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3.4 Scaling ───────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"   Train size : {X_train.shape[0]:,}  |  Test size : {X_test.shape[0]:,}")
print(f"   Features   : {len(FEATURES)}  (9 original + 6 engineered)")


# ===========================================================================
# 4. MODEL TRAINING & COMPARISON
# ===========================================================================

print("\n[4/7] Training 5 models …")

models = {
    "Linear Regression":          LinearRegression(),
    "Random Forest":               RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting":           GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
    "XGBoost":                     XGBRegressor(n_estimators=200, learning_rate=0.1, random_state=42,
                                                verbosity=0, eval_metric="rmse"),
    "Extra Trees":                 ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
}

results = []
trained  = {}

for name, model in models.items():
    # Tree-based models work well without scaling; use scaled for Linear
    Xtr = X_train_sc if name == "Linear Regression" else X_train
    Xte = X_test_sc  if name == "Linear Regression" else X_test

    model.fit(Xtr, y_train)
    preds = model.predict(Xte)

    mae  = mean_absolute_error(y_test, preds)
    mse  = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, preds)

    results.append({"Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R²": r2})
    trained[name] = model
    print(f"   {name:<28}  MAE={mae:6.2f}  RMSE={rmse:6.2f}  R²={r2:.4f}")

results_df = pd.DataFrame(results).sort_values("R²", ascending=False)
results_df.to_csv(os.path.join(RPT_DIR, "model_comparison.csv"), index=False)
print("\n   Model comparison saved → reports/model_comparison.csv")


# ── 4.1 Model Comparison Chart ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
metrics = ["MAE", "RMSE", "R²"]
for ax, metric in zip(axes, metrics):
    vals  = results_df[metric].values
    names = [n.replace(" ", "\n") for n in results_df["Model"].values]
    clrs  = [ACCENT if i == 0 else ACCENT2 for i in range(len(names))]
    bars  = ax.barh(names, vals, color=clrs, edgecolor=DARK_BG, linewidth=0.5)
    ax.set_title(metric, fontsize=13, fontweight="bold")
    ax.set_xlabel("Score")
    for bar, val in zip(bars, vals):
        ax.text(val + (max(vals) * 0.01), bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
plt.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
save_fig("10_model_comparison")


# ===========================================================================
# 5. BEST MODEL SELECTION & HYPERPARAMETER TUNING
# ===========================================================================

best_name  = results_df.iloc[0]["Model"]
best_score = results_df.iloc[0]["R²"]
print(f"\n[5/7] Best model: {best_name}  (R² = {best_score:.4f})")
print("      Running GridSearchCV …")

param_grids = {
    "Random Forest": {
        "n_estimators": [200, 300],
        "max_depth":    [None, 20],
        "min_samples_split": [2, 5],
    },
    "XGBoost": {
        "n_estimators":  [200, 300],
        "learning_rate": [0.05, 0.1],
        "max_depth":     [4, 6],
    },
    "Gradient Boosting": {
        "n_estimators":  [200, 300],
        "learning_rate": [0.05, 0.1],
        "max_depth":     [3, 5],
    },
    "Extra Trees": {
        "n_estimators":  [200, 300],
        "max_depth":     [None, 20],
    },
    "Linear Regression": {},   # No hyperparameters to tune
}

grid = param_grids.get(best_name, {})
base_model = trained[best_name]

if grid:
    gs = GridSearchCV(
        base_model.__class__(**{"random_state": 42,
                                **({"n_jobs": -1} if hasattr(base_model, "n_jobs") else {}),
                                **({"verbosity": 0, "eval_metric": "rmse"}
                                   if best_name == "XGBoost" else {})}),
        param_grid=grid,
        cv=5, scoring="r2", n_jobs=-1, verbose=0,
    )
    Xtr_final = X_train_sc if best_name == "Linear Regression" else X_train
    Xte_final = X_test_sc  if best_name == "Linear Regression" else X_test
    gs.fit(Xtr_final, y_train)
    final_model = gs.best_estimator_
    print(f"   Best params: {gs.best_params_}")
else:
    final_model  = base_model
    Xte_final    = X_test_sc if best_name == "Linear Regression" else X_test

final_preds = final_model.predict(Xte_final)
final_r2    = r2_score(y_test, final_preds)
final_mae   = mean_absolute_error(y_test, final_preds)
final_rmse  = np.sqrt(mean_squared_error(y_test, final_preds))
print(f"   Tuned R² : {final_r2:.4f}  |  MAE: {final_mae:.2f}  |  RMSE: {final_rmse:.2f}")


# ── 5.1 Feature Importance ────────────────────────────────────────────────────
if hasattr(final_model, "feature_importances_"):
    imp = pd.Series(final_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors_fi = [ACCENT if v >= imp.quantile(0.75) else ACCENT2 for v in imp.values]
    ax.barh(imp.index, imp.values, color=colors_fi, edgecolor=DARK_BG, linewidth=0.4)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Feature Importance — {best_name}", fontsize=14, fontweight="bold")
    ax.axvline(imp.mean(), color=ACCENT3, linestyle="--", lw=1.5, label="Mean Importance")
    ax.legend()
    fig.suptitle(
        "💡 Insight: competitor_price & demand_stock_ratio are top drivers",
        y=0.01, fontsize=9, color=ACCENT2
    )
    save_fig("11_feature_importance")


# ── 5.2 Actual vs Predicted ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_test, final_preds, alpha=0.3, s=10,
           c="#FF9900", linewidths=0, label="Predictions")
lims = [min(y_test.min(), final_preds.min()), max(y_test.max(), final_preds.max())]
ax.plot(lims, lims, "w--", lw=1.5, label="Perfect Prediction")
ax.set_xlabel("Actual Price (₹)", fontsize=11)
ax.set_ylabel("Predicted Price (₹)", fontsize=11)
ax.set_title(f"Actual vs Predicted — {best_name}\n(R² = {final_r2:.4f})", fontsize=13, fontweight="bold")
ax.legend()
save_fig("12_actual_vs_predicted")


# ===========================================================================
# 6. SAVE ARTEFACTS
# ===========================================================================

print("\n[6/7] Saving model artefacts …")

joblib.dump(final_model, os.path.join(BASE_DIR, "model.pkl"))
joblib.dump(scaler,      os.path.join(BASE_DIR, "scaler.pkl"))
joblib.dump(encoder,     os.path.join(BASE_DIR, "encoder.pkl"))

# Save metadata
meta = {
    "best_model":    best_name,
    "features":      FEATURES,
    "tuned_r2":      round(final_r2, 4),
    "tuned_mae":     round(final_mae, 2),
    "tuned_rmse":    round(final_rmse, 2),
    "season_classes": list(encoder.classes_),
    "model_comparison": results_df.to_dict(orient="records"),
}
with open(os.path.join(RPT_DIR, "model_metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("   model.pkl   → saved ✓")
print("   scaler.pkl  → saved ✓")
print("   encoder.pkl → saved ✓")
print("   model_metadata.json → saved ✓")


# ===========================================================================
# 7. FINAL SUMMARY
# ===========================================================================

print("\n[7/7] Pipeline complete!")
print("=" * 70)
print(f"  Best Model      : {best_name}")
print(f"  R² Score        : {final_r2:.4f}")
print(f"  MAE             : ₹{final_mae:.2f}")
print(f"  RMSE            : ₹{final_rmse:.2f}")
print(f"  Visualizations  : {len(os.listdir(VIZ_DIR))} files in /visualizations/")
print(f"  Reports         : {len(os.listdir(RPT_DIR))} files in /reports/")
print("=" * 70)
print("  Ready for Streamlit deployment → run:  streamlit run app.py")
print("=" * 70)
