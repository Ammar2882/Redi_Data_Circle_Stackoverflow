# =============================================================================
# Stack Overflow 2025 survey: salary prediction, step by step
#   1. Load + clean target
#   2. Encode every column (one section per column)
#   3. Train / test split
#   4. Baseline models  (mean predictor, then Ridge regression)
#   5. CatBoost model
#   6. Compare + feature importance
#
# Run top to bottom. Sections are marked with "# %%" so you can also run
# them cell by cell in VS Code / Spyder / Jupytext.
# =============================================================================

# %% 0. Setup ------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from catboost import CatBoostRegressor, Pool

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

CSV_PATH = "./data/results.csv"   # <- change to your path
MIN_SALARY, MAX_SALARY = 1_000, 500_000           # drop implausible salaries
RANDOM_STATE = 42

COLS = [
    "Country", "Age", "EdLevel", "Employment", "MainBranch", "WorkExp",
    "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry",
    "LanguageHaveWorkedWith", "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith", "ConvertedCompYearly",
]


# %% 1. Load + clean the target ------------------------------------------------
raw = pd.read_csv(CSV_PATH, usecols=COLS)
print("raw shape:", raw.shape)

df = raw[raw["ConvertedCompYearly"].notna()].copy()           # need a salary
df = df[df["ConvertedCompYearly"].between(MIN_SALARY, MAX_SALARY)]
print("rows with usable salary:", len(df))

# Salary is heavily right-skewed -> model log(salary). Invert with expm1 later.
df["log_salary"] = np.log1p(df["ConvertedCompYearly"])


# %% 2. ENCODING, one column at a time -----------------------------------------
# Rule of thumb used below:
#   ordinal (natural order)      -> integer codes
#   nominal (no order)           -> keep as clean string category
#                                   (one-hot for Ridge, native for CatBoost)
#   binary                       -> 0/1 flag
#   "Unknown"/missing            -> own flag or own category, never a fake rank

X = pd.DataFrame(index=df.index)     # the feature table we build up
ORDINAL, BINARY, NUMERIC, NOMINAL, MULTIHOT = [], [], [], [], []   # bookkeeping


def top_group(s, min_n):
    """Group categories with fewer than min_n rows into 'Other'; NaN -> 'Unknown'."""
    s = s.fillna("Unknown")
    counts = s.value_counts()
    keep = counts[counts >= min_n].index
    return s.where(s.isin(keep), "Other")


# --- 2.1 Age: ordinal -----------------------------------------------------------
age_map = {
    "18-24 years old": 1, "25-34 years old": 2, "35-44 years old": 3,
    "45-54 years old": 4, "55-64 years old": 5, "65 years or older": 6,
}  # "Prefer not to say" and real NaN are not in the map -> NaN
X["Age_ord"] = df["Age"].map(age_map)
X["Age_missing"] = X["Age_ord"].isna().astype(int)
ORDINAL.append("Age_ord"); BINARY.append("Age_missing")

# --- 2.2 EdLevel: ordinal, collapsed ---------------------------------------------
# Primary + Secondary merged (Primary has too few rows to trust on its own).
# "Other" and missing have no rank -> NaN + missing flag.
def edu_group(v):
    if pd.isna(v):
        return np.nan
    if v.startswith("Primary") or v.startswith("Secondary"):
        return 0
    if v.startswith("Some college"):
        return 1
    if v.startswith("Associate"):
        return 1          # treated like 'some college' level (small group)
    if v.startswith("Bachelor"):
        return 2
    if v.startswith("Master"):
        return 3
    if v.startswith("Professional"):
        return 4
    return np.nan         # "Other (please specify):"

X["Edu_ord"] = df["EdLevel"].apply(edu_group)
X["Edu_missing"] = X["Edu_ord"].isna().astype(int)
ORDINAL.append("Edu_ord"); BINARY.append("Edu_missing")

# --- 2.3 Employment: nominal (NO order) -------------------------------------------
emp_map = {
    "Employed": "Employed",
    "Independent contractor, freelancer, or self-employed": "Freelancer",
    "Student": "Student",
}
X["Employment_grp"] = df["Employment"].map(emp_map).fillna("Other")
NOMINAL.append("Employment_grp")

# --- 2.4 MainBranch: binary flag ----------------------------------------------------
X["Is_pro_dev"] = (df["MainBranch"] == "I am a developer by profession").astype(int)
BINARY.append("Is_pro_dev")

# --- 2.5 WorkExp, YearsCode: numeric -------------------------------------------------
# Both are already numeric in the 2025 file. Missing values are imputed by the
# Ridge pipeline (median) and left as NaN for CatBoost.
#X["WorkExp"] = df["WorkExp"]
X["YearsCode"] = df["YearsCode"]
#NUMERIC += ["WorkExp", "YearsCode"]
NUMERIC = ["YearsCode"]  # WorkExp is not in the 2025 survey, so we drop it

# --- 2.6 DevType: nominal, rare levels grouped ------------------------------------------
X["DevType_grp"] = top_group(df["DevType"], 300)
NOMINAL.append("DevType_grp")

# --- 2.7 OrgSize: ordinal ------------------------------------------------------------------
org_map = {
    "Just me - I am a freelancer, sole proprietor, etc.": 1,
    "Less than 20 employees": 2,
    "20 to 99 employees": 3,
    "100 to 499 employees": 4,
    "500 to 999 employees": 5,
    "1,000 to 4,999 employees": 6,
    "5,000 to 9,999 employees": 7,
    "10,000 or more employees": 8,
}  # "I don't know" / NaN -> NaN
X["OrgSize_ord"] = df["OrgSize"].map(org_map)
X["OrgSize_missing"] = X["OrgSize_ord"].isna().astype(int)
ORDINAL.append("OrgSize_ord"); BINARY.append("OrgSize_missing")

# --- 2.8 ICorPM: two flags (IC is the baseline) -------------------------------------------------
X["Is_manager"] = (df["ICorPM"] == "People manager").astype(int)
X["ICorPM_missing"] = df["ICorPM"].isna().astype(int)
BINARY += ["Is_manager", "ICorPM_missing"]

# --- 2.9 RemoteWork: nominal with short labels -----------------------------------------------------
remote_map = {
    "Remote": "Remote",
    "Hybrid (some remote, leans heavy to in-person)": "Hybrid_office",
    "Hybrid (some in-person, leans heavy to flexibility)": "Hybrid_flex",
    "In-person": "In_person",
    "Your choice (very flexible, you can come in when you want or just as needed)": "Flexible_choice",
}
X["Remote_grp"] = df["RemoteWork"].map(remote_map).fillna("Unknown")
NOMINAL.append("Remote_grp")

# --- 2.10 Industry: nominal ----------------------------------------------------------------------------
X["Industry_grp"] = df["Industry"].replace({"Other:": "Other"}).fillna("Unknown")
NOMINAL.append("Industry_grp")

# --- 2.11 Country: nominal, high cardinality -> group rare countries ------------------------------------
X["Country_grp"] = top_group(df["Country"], 150)
NOMINAL.append("Country_grp")

# --- 2.12 Multi-select columns -> multi-hot (0/1 per item) + a count ----------------------------------------
def multi_hot(col, prefix, top_n):
    """'Python;SQL;Rust' -> one 0/1 column per frequent item, plus how many were picked."""
    dummies = df[col].fillna("").str.get_dummies(sep=";")
    dummies = dummies.drop(columns=[c for c in dummies.columns if c == ""], errors="ignore")
    top = dummies.sum().nlargest(top_n).index
    out = dummies[top].add_prefix(prefix + "_")
    out[prefix + "_count"] = dummies.sum(axis=1).where(df[col].notna())   # NaN if unanswered
    out[prefix + "_missing"] = df[col].isna().astype(int)
    return out

for col, prefix, n in [("LanguageHaveWorkedWith", "lang", 15),
                       ("DatabaseHaveWorkedWith", "db", 10),
                       ("PlatformHaveWorkedWith", "plat", 10)]:
    mh = multi_hot(col, prefix, n)
    X = pd.concat([X, mh], axis=1)
    MULTIHOT += list(mh.columns)

y = df["log_salary"]

print(f"\nfeature table: {X.shape[0]} rows x {X.shape[1]} columns")
print("  ordinal :", ORDINAL)
print("  nominal :", NOMINAL)
print("  binary  :", BINARY)
print("  numeric :", NUMERIC)
print("  multihot:", len(MULTIHOT), "columns")

# Handy for inspection: look at the encoded table
# X.head(10)


# %% 3. Train / test split -------------------------------------------------------
# Split BEFORE any fitting (imputers, scalers, encoders, models) to avoid leakage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\ntrain: {len(X_train)} rows | test: {len(X_test)} rows")

def report(name, y_true_log, y_pred_log):
    """Metrics on the log scale (what we train on) and in USD (easier to read)."""
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    r2 = r2_score(y_true_log, y_pred_log)
    mae_usd = mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))
    print(f"{name:32s} R2={r2:6.3f} | RMSE(log)={rmse_log:5.3f} | MAE=${mae_usd:,.0f}")
    return dict(model=name, R2=r2, RMSE_log=rmse_log, MAE_usd=mae_usd)

results = []


# %% 4a. Baseline 0: predict the training mean --------------------------------------
# Anything worse than this is useless; it is the floor.
mean_pred = np.full(len(y_test), y_train.mean())
results.append(report("Baseline: predict mean", y_test, mean_pred))


# %% 4b. Baseline 1: Ridge regression ---------------------------------------------------
# Linear models need: no NaN, scaled numbers, nominal columns one-hot encoded.
# All of that happens INSIDE the pipeline, so it is learned on training data only.
num_cols = ORDINAL + NUMERIC + [c for c in MULTIHOT if c.endswith("_count")]
bin_cols = BINARY + [c for c in MULTIHOT if not c.endswith("_count")]

ridge_pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), num_cols),
    ("bin", "passthrough", bin_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), NOMINAL),
])
ridge = Pipeline([("pre", ridge_pre), ("model", Ridge(alpha=10.0))])
ridge.fit(X_train, y_train)
results.append(report("Ridge regression", y_test, ridge.predict(X_test)))

# Which Ridge coefficients are biggest? (scaled, so comparable across numeric cols)
names = ridge.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(ridge.named_steps["model"].coef_, index=names).sort_values(key=abs, ascending=False)
print("\nTop 12 Ridge coefficients (log-salary units):")
print(coefs.head(12).round(3))


# %% 5. CatBoost ------------------------------------------------------------------------
# CatBoost differences vs Ridge:
#   - nominal columns are passed as plain strings via cat_features (no one-hot)
#   - NaN in numeric columns is fine
#   - no scaling needed
# Only the nominal columns change encoding; everything else is reused as-is.
X_cb = X.copy()
for c in NOMINAL:
    X_cb[c] = X_cb[c].astype(str)

Xtr_cb, Xte_cb = X_cb.loc[X_train.index], X_cb.loc[X_test.index]

# carve a validation set out of TRAIN for early stopping (test stays untouched)
Xtr_fit, Xval, ytr_fit, yval = train_test_split(
    Xtr_cb, y_train, test_size=0.15, random_state=RANDOM_STATE
)

cb = CatBoostRegressor(
    iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=5,
    loss_function="RMSE", random_seed=RANDOM_STATE, verbose=200,
    early_stopping_rounds=100,
)
cb.fit(Pool(Xtr_fit, ytr_fit, cat_features=NOMINAL),
       eval_set=Pool(Xval, yval, cat_features=NOMINAL),
       use_best_model=True)
print("best iteration:", cb.get_best_iteration())
results.append(report("CatBoost", y_test, cb.predict(Xte_cb)))


# %% 6. Compare + feature importance ---------------------------------------------------------
print("\n=== Test-set comparison ===")
print(pd.DataFrame(results).round(3).to_string(index=False))

imp = pd.Series(cb.get_feature_importance(), index=X_cb.columns).sort_values(ascending=False)
print("\nCatBoost top 20 features (importance %):")
print(imp.head(20).round(2))

# Importance rolled up to the original survey column
parent = {"Age_ord": "Age", "Age_missing": "Age", "Edu_ord": "EdLevel", "Edu_missing": "EdLevel",
          "Employment_grp": "Employment", "Is_pro_dev": "MainBranch",# "WorkExp": "WorkExp",
          "YearsCode": "YearsCode", "DevType_grp": "DevType", "OrgSize_ord": "OrgSize",
          "OrgSize_missing": "OrgSize", "Is_manager": "ICorPM", "ICorPM_missing": "ICorPM",
          "Remote_grp": "RemoteWork", "Industry_grp": "Industry", "Country_grp": "Country"}
for c in X_cb.columns:
    if c.startswith("lang_"): parent[c] = "LanguageHaveWorkedWith"
    if c.startswith("db_"):   parent[c] = "DatabaseHaveWorkedWith"
    if c.startswith("plat_"): parent[c] = "PlatformHaveWorkedWith"
by_col = imp.groupby(imp.index.map(parent)).sum().sort_values(ascending=False)
print("\nCatBoost importance by ORIGINAL column (%):")
print(by_col.round(1))

# Save encoded table so you can inspect/reuse it
X.assign(log_salary=y, ConvertedCompYearly=df["ConvertedCompYearly"]).to_csv(
    "encoded_features.csv", index=False)
print("\nsaved encoded_features.csv")