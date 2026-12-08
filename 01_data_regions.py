# =============================================================================
# 01_prepare_data.py
# Your cleaning + encoding steps, in the same order, ending with the data SAVED
# to disk so the modelling script (02_models.py) can just load it.
#
# Output folder  model_data/
#   cleaned_full.parquet   every cleaned/encoded column (for exploration)
#   X.parquet, y.parquet   the model features / target (index = ResponseId)
#                          (Country_grp built from TRAIN medians only, then applied to all rows)
#   X_train / X_test / y_train / y_test .parquet   the fixed train/test split
#   meta.json              feature lists, seed, cleaning log (reproducibility)
#
# Run:   python 01_prepare_data.py            (reads data/results.csv)
#        SO_CSV=/path/to/results.csv python 01_prepare_data.py
# =============================================================================
import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH = os.environ.get("SO_CSV", "data/results.csv")
OUT_DIR = "model_data"
RSEED = 42
os.makedirs(OUT_DIR, exist_ok=True)

cleaning_log = []          # saved to meta.json so the team can see what each step removed


def log(step, before, after):
    print(f"{step}: removed {before - after:,} | remaining {after:,}")
    cleaning_log.append({"step": step, "removed": int(before - after), "remaining": int(after)})


# ----------------------------------------------------------------------------
# 1. Load, remove duplicates (ignoring ResponseId, which is always unique)
# ----------------------------------------------------------------------------
raw = pd.read_csv(CSV_PATH)
print("raw shape:", raw.shape)

dup_cols = raw.columns.drop("ResponseId")
df = raw.drop_duplicates(subset=dup_cols).copy()
log("duplicate responses", len(raw), len(df))

# ----------------------------------------------------------------------------
# 2. Keep only the columns we use; keep ResponseId as the index so every row in
#    X / y can be traced back to the original survey response.
# ----------------------------------------------------------------------------
cols = ["ResponseId", "Country", "Age", "EdLevel", "Employment", "MainBranch", "WorkExp",
        "YearsCode", "DevType", "OrgSize", "ICorPM", "RemoteWork", "Industry",
        "LanguageHaveWorkedWith", "DatabaseHaveWorkedWith", "ConvertedCompYearly"]
df = df[cols].set_index("ResponseId")

before = len(df)
df = df[df["ConvertedCompYearly"].notna()].copy()
log("missing salary", before, len(df))

# ----------------------------------------------------------------------------
# 3. Respondent filter
# ----------------------------------------------------------------------------
mainbranch_filter = ["I am a developer by profession",
                     "I am not primarily a developer, but I write code sometimes as part of my work/studies"]
employment_filter = ["Employed", "Independent contractor, freelancer, or self-employed", "Student"]
before = len(df)
df = df[df["MainBranch"].isin(mainbranch_filter) & df["Employment"].isin(employment_filter)].copy()
log("respondent filter (MainBranch / Employment)", before, len(df))

# ----------------------------------------------------------------------------
# 4. Salary outliers (your three rules, applied together)
# ----------------------------------------------------------------------------
comp = df["ConvertedCompYearly"]
country_median = df.groupby("Country")["ConvertedCompYearly"].transform("median")
high_cutoff = comp.quantile(0.99)
too_low_for_country = comp < 0.10 * country_median
too_high = comp > high_cutoff
below_floor = comp < 1000
print(f"  <10% of country median: {too_low_for_country.sum()} | >99th pct (${high_cutoff:,.0f}): "
      f"{too_high.sum()} | <$1,000: {below_floor.sum()}")
before = len(df)
df = df[~(too_low_for_country | too_high | below_floor)].copy()
log("salary outliers", before, len(df))

# WorkExp: drop impossible values (NaN also drops here, since NaN <= 50 is False)
before = len(df)
df = df.loc[df["WorkExp"] <= 50].copy()
log("WorkExp > 50 or missing", before, len(df))

# ----------------------------------------------------------------------------
# 5. Unify the "did not answer" labels, fill the rest with Unknown
# ----------------------------------------------------------------------------
df = df.replace({"I don’t know": "Unknown",            # curly apostrophe as in the survey
                 "Prefer not to say": "Unknown",
                 "I prefer not to say": "Unknown"})
fill_cols = ["EdLevel", "OrgSize", "RemoteWork", "ICorPM", "Industry",
             "LanguageHaveWorkedWith", "DatabaseHaveWorkedWith"]
df[fill_cols] = df[fill_cols].fillna("Unknown")

# ----------------------------------------------------------------------------
# 6. Target: log(1 + salary). Predictions are converted back with np.expm1.
#    (Use ONE transform everywhere: log1p <-> expm1.)
# ----------------------------------------------------------------------------
df["log_salary"] = np.log1p(df["ConvertedCompYearly"])

# ----------------------------------------------------------------------------
# 7. ENCODINGS
# ----------------------------------------------------------------------------
# --- Age: ordinal; "Unknown" has no rank -> dropped (only a handful of rows) ---
age_map = {"18-24 years old": 1, "25-34 years old": 2, "35-44 years old": 3,
           "45-54 years old": 4, "55-64 years old": 5, "65 years or older": 6}
df["Age_ord"] = df["Age"].map(age_map)
before = len(df)
df = df.dropna(subset=["Age_ord"]).copy()
log("Age unknown", before, len(df))

# --- DevType: grouped nominal ---
dev_map = {
    "Developer, full-stack": "Full-stack", "Developer, back-end": "Back-end",
    "Developer, front-end": "Front-end", "Developer, mobile": "Mobile",
    "Developer, desktop or enterprise applications": "Desktop/Enterprise",
    "Developer, embedded applications or devices": "Embedded",
    "Developer, game or graphics": "Game/Graphics", "Architect, software or solutions": "Architecture",
    "Engineering manager": "Management", "Senior executive (C-suite, VP, etc.)": "Management",
    "Founder, technology or otherwise": "Management", "Project manager": "Management",
    "Product manager": "Management",
    "Data engineer": "Data/AI/Analytics", "AI/ML engineer": "Data/AI/Analytics",
    "Data scientist": "Data/AI/Analytics", "Applied scientist": "Data/AI/Analytics",
    "Developer, AI apps or physical AI": "Data/AI/Analytics", "Data or business analyst": "Data/AI/Analytics",
    "DevOps engineer or professional": "Infrastructure/Operations",
    "Cloud infrastructure engineer": "Infrastructure/Operations",
    "System administrator": "Infrastructure/Operations",
    "Database administrator or engineer": "Infrastructure/Operations",
    "Cybersecurity or InfoSec professional": "Security",
    "Developer, QA or test": "QA/Testing", "Support engineer or analyst": "IT Support",
    "Academic researcher": "Academic/Research", "Student": "Student", "Retired": "Retired",
    "Other (please specify):": "Other", "Financial analyst or engineer": "Other",
    "UX, Research Ops or UI design professional": "Other",
}
df["DevType_grp"] = df["DevType"].map(dev_map).fillna("Other")

# --- Education: group, then ordinal ---
# FIX: the old key had a trailing space ("...etc.) "), so Associate degrees never
# matched and ended up in "Unknown". The key below matches the real survey label.
edu_level = {
    "Bachelor’s degree (B.A., B.S., B.Eng., etc.)": "Bachelor",
    "Master’s degree (M.A., M.S., M.Eng., MBA, etc.)": "Master",
    "Professional degree (JD, MD, Ph.D, Ed.D, etc.)": "Professional",
    "Some college/university study without earning a degree": "Some college without degree",
    "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)": "Secondary school",
    "Associate degree (A.A., A.S., etc.)": "Associate",
    "Primary/elementary school": "Primary school",
    "Other (please specify):": "Others",
}
df["Education_grp"] = df["EdLevel"].map(edu_level).fillna("Unknown")
edu_map = {"Primary school": 0, "Secondary school": 0, "Some college without degree": 1,
           "Associate": 1,                      # same level as 'some college' (small group)
           "Bachelor": 2, "Master": 3, "Professional": 4}      # Others / Unknown -> NaN
df["Edu_ord"] = df["Education_grp"].map(edu_map)
df["Edu_missing"] = df["Edu_ord"].isna().astype(int)

# --- Multi-select columns -> multi-hot + count ---
# FIX: "Unknown" used to be counted as a real language/database, so unanswered
# rows got count = 1. Now Unknown is its own flag and the count is NaN for them.
def multi_hot(df, col, top_n=25, prefix=None):
    prefix = prefix or col
    dummies = df[col].str.get_dummies(sep=";")
    real = dummies.drop(columns="Unknown", errors="ignore")
    top = real.sum().nlargest(top_n).index                 # keep frequent items only
    out = real[top].add_prefix(prefix + "_")
    is_unknown = df[col].eq("Unknown")
    out[prefix + "_Unknown"] = is_unknown.astype(int)
    out[prefix + "_count"] = real.sum(axis=1).where(~is_unknown)   # how many selected
    return out

for col in ["LanguageHaveWorkedWith", "DatabaseHaveWorkedWith"]:
    df = pd.concat([df, multi_hot(df, col)], axis=1)

# --- Employment: nominal -> two flags (Employed is the baseline) ---
df["Emp_Freelancer"] = (df["Employment"] == "Independent contractor, freelancer, or self-employed").astype(int)
df["Emp_Student"] = (df["Employment"] == "Student").astype(int)

# --- MainBranch: binary ---
df["Is_pro_dev"] = (df["MainBranch"] == "I am a developer by profession").astype(int)

# --- OrgSize: ordinal (Unknown -> NaN + flag) ---
org_map = {"Just me - I am a freelancer, sole proprietor, etc.": 1, "Less than 20 employees": 2,
           "20 to 99 employees": 3, "100 to 499 employees": 4, "500 to 999 employees": 5,
           "1,000 to 4,999 employees": 6, "5,000 to 9,999 employees": 7, "10,000 or more employees": 8}
df["OrgSize_ord"] = df["OrgSize"].map(org_map)
df["OrgSize_missing"] = df["OrgSize_ord"].isna().astype(int)

# --- ICorPM: two flags ---
df["Is_manager"] = (df["ICorPM"] == "People manager").astype(int)
df["ICorPM_missing"] = (df["ICorPM"] == "Unknown").astype(int)

# --- RemoteWork: short nominal labels (+ optional score, not used as a feature) ---
remote_map = {"Remote": "Remote", "Hybrid (some remote, leans heavy to in-person)": "Hybrid_office",
              "Hybrid (some in-person, leans heavy to flexibility)": "Hybrid_flex",
              "In-person": "In_person",
              "Your choice (very flexible, you can come in when you want or just as needed)": "Flexible_choice",
              "Unknown": "Unknown"}
df["Remote_grp"] = df["RemoteWork"].map(remote_map).fillna("Unknown")
df["Remote_score"] = df["Remote_grp"].map({"In_person": 0, "Hybrid_office": 1, "Flexible_choice": 1,
                                           "Hybrid_flex": 1, "Remote": 2})

# --- Industry: nominal ---
df["Industry_grp"] = df["Industry"].replace({"Other:": "Other"}).fillna("Unknown")

# --- Country: grouped into "region + salary tier" groups ---------------------
# The groups use salary medians, so they are built AFTER the train/test split
# (section 9) from TRAIN rows only. Here we only prepare the geographic region
# of every country, which uses no salary information.
#   pip install country_converter
import logging, country_converter as coco
logging.getLogger("country_converter").setLevel(logging.ERROR)
_cc = coco.CountryConverter()
_names = df["Country"].dropna().unique().tolist()
_un = pd.Series(_cc.convert(_names, to="UNregion", not_found="Other"), index=_names)
_cont = pd.Series(_cc.convert(_names, to="continent", not_found="Other"), index=_names)

def _super_region(c):
    u, k = _un.get(c, "Other"), _cont.get(c, "Other")
    if u == "Northern America":
        return "North America"
    if k == "America":
        return "Latin America"
    return k if k in ("Europe", "Asia", "Africa", "Oceania") else "Other"

region = pd.Series({c: _super_region(c) for c in _names})
df["Region"] = df["Country"].map(region).fillna("Other")      # geography only, safe to keep

COUNTRY_MIN_N = 30      # countries with fewer TRAIN rows -> "<region>_small"
COUNTRY_TOL = 1.2       # merge countries whose median is within this ratio of the group's top

def build_country_groups(train_country, train_salary, region, min_n=COUNTRY_MIN_N, tol=COUNTRY_TOL):
    """Within each region, sort countries by TRAIN median salary and put them in the same
    group while their median is within `tol`x of the group's top country."""
    st = (pd.DataFrame({"c": train_country.values, "s": train_salary.values})
            .groupby("c").s.agg(["median", "count"]))
    mapping = {}
    for r in region.unique():
        cs = st[(st["count"] >= min_n) &
                (st.index.map(lambda c: region.get(c, "Other")) == r)
               ].sort_values("median", ascending=False)
        g, anchor = 0, None
        for c, row in cs.iterrows():
            if anchor is None or anchor / row["median"] > tol:
                g, anchor = g + 1, row["median"]
            mapping[c] = f"{r}_T{g}"
    return mapping, st

def apply_country_groups(country, mapping, region):
    return country.map(lambda c: mapping.get(c, f"{region.get(c, 'Other')}_small"))

# ----------------------------------------------------------------------------
# 8. Choose the model features  (edit these lists to add/remove features)
# ----------------------------------------------------------------------------
lang_db = [c for c in df.columns if c.startswith(("LanguageHaveWorkedWith_", "DatabaseHaveWorkedWith_"))]
nominal = ["Country_grp", "DevType_grp", "Remote_grp", "Industry_grp"]
numeric_and_flags = ["Age_ord", "Edu_ord", "Edu_missing", "OrgSize_ord", "OrgSize_missing",
                     "WorkExp",              # add "YearsCode" here if you want it back
                     "Emp_Freelancer", "Emp_Student", "Is_pro_dev", "Is_manager",
                     "ICorPM_missing"] + lang_db
features = nominal + numeric_and_flags

# Country_grp does not exist yet: it needs the split first (see section 9).
X = df[[f for f in features if f != "Country_grp"]].copy()
y = df["log_salary"].copy()
assert X.index.is_unique

# ----------------------------------------------------------------------------
# 9. Split ONCE, then build the Country groups from TRAIN rows only, then store.
#    (Country groups use salary medians -> building them before the split would
#     leak test information into the features.)
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RSEED)
print(f"\ntrain: {len(X_train):,} | test: {len(X_test):,}")

country_map, country_stats = build_country_groups(
    df.loc[X_train.index, "Country"].fillna("Unknown"),
    df.loc[X_train.index, "ConvertedCompYearly"], region)

X_train, X_test, X = X_train.copy(), X_test.copy(), X.copy()
for part in (X_train, X_test, X):
    part["Country_grp"] = apply_country_groups(df.loc[part.index, "Country"].fillna("Unknown"),
                                               country_map, region)
X_train, X_test, X = X_train[features], X_test[features], X[features]     # fixed column order
df["Country_grp"] = apply_country_groups(df["Country"].fillna("Unknown"), country_map, region)

print(f"Country_grp: {X_train['Country_grp'].nunique()} groups from {df['Country'].nunique()} countries")
for g, members in pd.Series(country_map).groupby(pd.Series(country_map)).groups.items():
    med = country_stats.loc[list(members), "median"]
    print(f"  {g:20s} {len(members):2d} countries | median {med.min()/1000:5.0f}k-{med.max()/1000:5.0f}k")
print(f"X: {X.shape} | y: {y.shape}")
print("NaN per feature (only expected in ordinal/count columns):")
print(X.isna().sum()[X.isna().sum() > 0])

# ----------------------------------------------------------------------------
# 10. Store everything
# ----------------------------------------------------------------------------
df.to_parquet(f"{OUT_DIR}/cleaned_full_region.parquet")
X.to_parquet(f"{OUT_DIR}/X_region.parquet")
y.to_frame("log_salary").to_parquet(f"{OUT_DIR}/y_region.parquet")
X_train.to_parquet(f"{OUT_DIR}/X_train_region.parquet")
X_test.to_parquet(f"{OUT_DIR}/X_test_region.parquet")
y_train.to_frame("log_salary").to_parquet(f"{OUT_DIR}/y_train_region.parquet")
y_test.to_frame("log_salary").to_parquet(f"{OUT_DIR}/y_test_region.parquet")

meta = {"csv": CSV_PATH, "seed": RSEED, "test_size": 0.2, "target": "log1p(ConvertedCompYearly)",
        "n_rows": int(len(X)), "n_features": int(X.shape[1]),
        "nominal": nominal, "numeric_and_flags": numeric_and_flags,
        "country_grouping": {"min_n": COUNTRY_MIN_N, "tol": COUNTRY_TOL, "built_from": "train rows only",
                             "mapping": country_map},
        "cleaning_log": cleaning_log}
with open(f"{OUT_DIR}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print(f"\nsaved to {OUT_DIR}/ :", sorted(os.listdir(OUT_DIR)))