# =============================================================================
# 02_models.py
# Loads the stored split from model_data/ (made by 01_prepare_data.py) and fits:
#   Baseline A : predict the training mean
#   Baseline B : predict the mean salary of the respondent's country group
#   Baseline C : Ridge regression
#   Model      : CatBoost
# Results, predictions, models and plots are saved to results/
# =============================================================================
import json, os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from catboost import CatBoostRegressor, Pool

DATA_DIR, OUT_DIR = "model_data", "results"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Load the stored data (same split for every model and every person)
# ----------------------------------------------------------------------------
def load_model_data(data_dir=DATA_DIR):
    meta = json.load(open(f"{data_dir}/meta.json"))
    X_train = pd.read_parquet(f"{data_dir}/X_train_region.parquet")
    X_test = pd.read_parquet(f"{data_dir}/X_test_region.parquet")
    y_train = pd.read_parquet(f"{data_dir}/y_train_region.parquet")["log_salary"]
    y_test = pd.read_parquet(f"{data_dir}/y_test_region.parquet")["log_salary"]
    return X_train, X_test, y_train, y_test, meta["nominal"], meta["numeric_and_flags"], meta

X_train, X_test, y_train, y_test, nominal, numeric_and_flags, meta = load_model_data()
SEED = meta["seed"]
print(f"train: {len(X_train):,} | test: {len(X_test):,} | features: {X_train.shape[1]}")

# ----------------------------------------------------------------------------
# 2. Metrics helper: log scale (what we train on) + USD (easy to explain)
# ----------------------------------------------------------------------------
results, predictions = [], {}

def report(name, y_true_log, y_pred_log):
    y_pred_log = np.asarray(y_pred_log)
    actual, pred = np.expm1(y_true_log), np.expm1(y_pred_log)
    row = dict(model=name,
               R2=r2_score(y_true_log, y_pred_log),
               RMSE_log=float(np.sqrt(mean_squared_error(y_true_log, y_pred_log))),
               MAE_usd=mean_absolute_error(actual, pred),
               median_abs_pct_error=float(np.median(np.abs(pred / actual - 1)) * 100),
               within_30pct=float(np.mean(np.abs(pred / actual - 1) <= 0.30) * 100))
    results.append(row)
    predictions[name] = y_pred_log
    print(f"{name:26s} R2={row['R2']:6.3f} | RMSE(log)={row['RMSE_log']:5.3f} | "
          f"MAE=${row['MAE_usd']:>7,.0f} | median error={row['median_abs_pct_error']:4.0f}% | "
          f"within 30%={row['within_30pct']:4.0f}%")

# ----------------------------------------------------------------------------
# 3. Baseline A: predict the training mean (the floor)
# ----------------------------------------------------------------------------
report("A: predict mean", y_test, np.full(len(y_test), y_train.mean()))

# ----------------------------------------------------------------------------
# 4. Baseline B: predict the mean of the respondent's country GROUP (region + salary tier)
#    Shows how much of the score is "just country".
# ----------------------------------------------------------------------------
country_mean = y_train.groupby(X_train["Country_grp"]).mean()
pred_b = X_test["Country_grp"].map(country_mean).fillna(y_train.mean())
report("B: country-group mean", y_test, pred_b)

# ----------------------------------------------------------------------------
# 5. Baseline C: Ridge regression
#    Imputing, scaling and one-hot all happen INSIDE the pipeline (fit on train only).
# ----------------------------------------------------------------------------
ridge = Pipeline([
    ("pre", ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), numeric_and_flags),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), nominal),
    ])),
    ("model", Ridge(alpha=10.0)),
])
ridge.fit(X_train, y_train)
report("C: Ridge regression", y_test, ridge.predict(X_test))

names = ridge.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(ridge.named_steps["model"].coef_, index=names).sort_values(key=abs, ascending=False)
coefs.to_csv(f"{OUT_DIR}/ridge_coefficients.csv", header=["coef_log_salary"])
joblib.dump(ridge, f"{OUT_DIR}/ridge.joblib")

# ----------------------------------------------------------------------------
# 6. CatBoost: nominal columns are passed as plain strings (no one-hot)
#    A validation slice of TRAIN is used for early stopping; the test set is untouched.
# ----------------------------------------------------------------------------
Xtr, Xte = X_train.copy(), X_test.copy()
for c in nominal:
    Xtr[c], Xte[c] = Xtr[c].astype(str), Xte[c].astype(str)

Xfit, Xval, yfit, yval = train_test_split(Xtr, y_train, test_size=0.15, random_state=SEED)
cb = CatBoostRegressor(iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
                       loss_function="RMSE", random_seed=SEED, verbose=0,
                       early_stopping_rounds=100)
cb.fit(Pool(Xfit, yfit, cat_features=nominal),
       eval_set=Pool(Xval, yval, cat_features=nominal), use_best_model=True)
print(f"CatBoost best iteration: {cb.get_best_iteration()} | "
      f"train RMSE={cb.get_best_score()['learn']['RMSE']:.3f} | "
      f"validation RMSE={cb.get_best_score()['validation']['RMSE']:.3f}")
report("D: CatBoost", y_test, cb.predict(Xte))
cb.save_model(f"{OUT_DIR}/catboost.cbm")

# ----------------------------------------------------------------------------
# 7. Compare + feature importance
# ----------------------------------------------------------------------------
res = pd.DataFrame(results).round(3)
res.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
print("\n=== Test-set comparison ===")
print(res.to_string(index=False))

imp = pd.Series(cb.get_feature_importance(), index=Xtr.columns).sort_values(ascending=False)
imp.to_csv(f"{OUT_DIR}/catboost_feature_importance.csv", header=["importance_pct"])
print("\nCatBoost top 15 features (%):")
print(imp.head(15).round(2))

by_col = imp.groupby(imp.index.map(lambda c: "LanguageHaveWorkedWith" if c.startswith("LanguageHaveWorkedWith")
                                   else "DatabaseHaveWorkedWith" if c.startswith("DatabaseHaveWorkedWith") else c)).sum()
print("\nImportance rolled up (multi-hot columns combined):")
print(by_col.sort_values(ascending=False).round(1).head(12))

# ----------------------------------------------------------------------------
# 8. Save predictions (index = ResponseId) and a diagnostic plot for CatBoost
# ----------------------------------------------------------------------------
pred_df = pd.DataFrame({"actual_usd": np.expm1(y_test)}, index=y_test.index)
for k, v in predictions.items():
    pred_df[f"pred_{k.split(':')[0]}"] = np.expm1(v)
pred_df.to_parquet(f"{OUT_DIR}/test_predictions.parquet")

p = np.expm1(predictions["D: CatBoost"]); a = np.expm1(y_test.values)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].scatter(a, p, s=4, alpha=0.3)
ax[0].plot([1e3, 5e5], [1e3, 5e5], "r--", lw=1)
ax[0].set(xscale="log", yscale="log", xlabel="actual salary (USD)", ylabel="predicted (USD)",
          title="CatBoost: predicted vs actual (test set)")
ax[1].hist(y_test.values - predictions["D: CatBoost"], bins=60)
ax[1].set(xlabel="residual (log scale)", title="Residuals")
fig.tight_layout(); fig.savefig(f"{OUT_DIR}/catboost_diagnostics.png", dpi=130)
print(f"\nsaved to {OUT_DIR}/ :", sorted(os.listdir(OUT_DIR)))