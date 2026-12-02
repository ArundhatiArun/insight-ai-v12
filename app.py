from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix
from scipy.stats import chi2_contingency
from sklearn.base import clone
import uuid
from io import BytesIO
import traceback

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
MODEL_STORE = {}

DOMAIN_KEYWORDS = {
    "Retail / Business": ["sales","sale","revenue","price","product","quantity","invoice",
                          "transaction","discount","profit","customer","order","amount","units","marketing"],
    "Healthcare": ["patient","diagnosis","glucose","blood","heart","pressure","bmi","cholesterol",
                   "hospital","medical","disease","age"],
    "Education": ["student","marks","grade","score","attendance","exam","gpa","cgpa","study",
                  "assignment","performance"],
    "Finance": ["loan","credit","balance","interest","income","debt","payment","default",
                "investment","stock","return","risk"],
    "HR": ["employee","salary","department","attrition","job","experience","satisfaction",
           "hiring","employeeid","tenure"],
    "Transportation": ["passenger","survived","pclass","embarked","fare","ticket","cabin",
                       "flight","trip","distance","vehicle","transport"],
}

def clean_col(c):
    return str(c).strip()

def numeric_cols(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_cols(df):
    """Columns that need categorical-to-numeric transformation."""
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def encode_features_for_models(df, max_onehot_categories=30, max_model_features=500):
    """Build numeric + one-hot features for mathematical selection.

    All levels of an accepted categorical column are retained (drop_first=False).
    Very high-cardinality columns are excluded as a whole with an explicit reason;
    frequency encoding is never used. The cap is intentionally high and is not used
    to silently remove individual dummy columns.
    """
    cats = categorical_cols(df)
    nums = numeric_cols(df)
    frames = [df[nums].apply(pd.to_numeric, errors="coerce")] if nums else []
    summaries, skipped, feature_origin = [], [], {}
    n = max(1, len(df))
    for c in cats:
        name = clean_col(c)
        s = df[c].astype("string").fillna("Missing")
        nunique = int(s.nunique(dropna=False))
        counts = s.value_counts(dropna=False)
        top = [{"category": str(k), "count": int(v)} for k, v in counts.head(8).items()]
        low = name.lower()
        uniqueness = nunique / n
        identifier = low in {"id", "index", "rowid", "record_id", "passengerid"} or low.endswith("_id") or low.endswith(" id") or (nunique >= 100 and uniqueness >= .85)
        if identifier:
            reason = f"Identifier-like/high-cardinality column ({nunique} categories across {len(df)} rows); excluded as a whole to avoid record-label overfitting."
            skipped.append({"column": name, "reason": reason})
            summaries.append({"column": name, "categories": nunique, "encoded": 0, "status": "EXCLUDED", "method": "Excluded (identifier/high cardinality)", "top": top})
            continue
        if nunique > max_onehot_categories:
            reason = f"{nunique} categories exceeds the configured one-hot limit of {max_onehot_categories}; the entire source column is excluded rather than frequency-encoded or partially encoded."
            skipped.append({"column": name, "reason": reason})
            summaries.append({"column": name, "categories": nunique, "encoded": 0, "status": "EXCLUDED", "method": "Excluded (one-hot limit)", "top": top})
            continue
        d = pd.get_dummies(s, prefix=name, prefix_sep=" = ", dtype=float, drop_first=False)
        d.columns = [str(x) for x in d.columns]
        frames.append(d)
        for col in d.columns:
            feature_origin[col] = {"source": name, "method": "One-Hot"}
        summaries.append({"column": name, "categories": nunique, "encoded": int(d.shape[1]), "status": "ONE-HOT", "method": "One-Hot (all categories retained)", "top": top})
    combined = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=df.index)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    # Remove identifier-like numeric predictors but never the target is handled by callers.
    for c in list(combined.columns):
        low = clean_col(c).lower()
        if low in {"id", "index", "passengerid", "record_id"} or low.endswith("_id") or low.endswith(" id"):
            combined = combined.drop(columns=[c])
            skipped.append({"column": clean_col(c), "reason": "Identifier-like numeric column excluded from feature analysis."})
    if combined.shape[1] > max_model_features:
        # Drop whole categorical source columns, never individual levels from a one-hot block.
        sources = []
        for c in cats:
            source = clean_col(c)
            block = [name for name, origin in feature_origin.items() if origin.get("source") == source and name in combined.columns]
            if block: sources.append((len(block), source, block))
        for block_size, source, block in sorted(sources, reverse=True):
            if combined.shape[1] <= max_model_features: break
            combined = combined.drop(columns=block, errors="ignore")
            feature_origin = {k:v for k,v in feature_origin.items() if k not in block}
            for item in summaries:
                if item["column"] == source:
                    item.update({"encoded":0,"status":"EXCLUDED","method":"Excluded (total feature-space limit)"})
                    break
            skipped.append({"column":source,"reason":f"Entire one-hot column excluded to keep the complete feature space within {max_model_features} features; no individual category levels were dropped."})
        if combined.shape[1] > max_model_features:
            raise ValueError(f"There are {combined.shape[1]} numerical columns alone, exceeding the safe feature-space limit ({max_model_features}). Remove irrelevant columns before analysis.")
    numeric_set = set(nums)
    return {"categorical_columns": [clean_col(c) for c in cats], "numeric_columns": [clean_col(c) for c in nums],
            "summaries": summaries, "encoded_columns": [clean_col(c) for c in combined.columns if c not in numeric_set],
            "encoded_count": len([c for c in combined.columns if c not in numeric_set]), "skipped": skipped,
            "combined": combined, "feature_origin": feature_origin}


def build_full_pearson_frame(df):
    """Pearson matrix contains numeric columns only; categories remain grouped elsewhere."""
    numeric = df.select_dtypes(include=[np.number]).copy()
    skipped = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            n=max(1,len(df)); nunique=int(df[col].nunique(dropna=True)); low=clean_col(col).lower()
            if low in {"id","index","rowid","record_id","passengerid"} or low.endswith("_id") or low.endswith(" id") or (nunique>=100 and nunique/n>=.85):
                skipped.append({"column":clean_col(col),"reason":"Identifier-like/high-cardinality categorical column; excluded from association summaries."})
    return numeric, [], skipped


def pearson_from_frame(frame, categorical_encoded=None):
    """Pearson correlations between numerical columns only."""
    if frame.shape[1] < 2:
        return {"columns":[clean_col(c) for c in frame.columns],"matrix":[],"pairs":[],"categorical_pairs":[]}
    nf=frame.apply(pd.to_numeric,errors="coerce"); corr=nf.corr(method="pearson")
    cols=[clean_col(c) for c in corr.columns]
    matrix=[[None if pd.isna(v) else round(float(v),4) for v in corr.loc[a,corr.columns]] for a in corr.columns]
    pairs=[]
    for i,a in enumerate(corr.columns):
        for b in corr.columns[i+1:]:
            r=corr.loc[a,b]
            if pd.notna(r): pairs.append({"x":clean_col(a),"y":clean_col(b),"r":round(float(r),4),"categorical_link":False})
    pairs.sort(key=lambda z:abs(z["r"]),reverse=True)
    return {"columns":cols,"matrix":matrix,"pairs":pairs,"categorical_pairs":[]}


def categorical_associations(df, max_categories=30):
    """Pairwise categorical association with Cramer's V, not mixed into Pearson."""
    cats=[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True)<=max_categories]
    results=[]
    for i,a in enumerate(cats):
        for b in cats[i+1:]:
            tab=pd.crosstab(df[a].fillna("Missing").astype(str),df[b].fillna("Missing").astype(str))
            if tab.shape[0]<2 or tab.shape[1]<2: continue
            try:
                chi2=chi2_contingency(tab,correction=False)[0]; n=int(tab.to_numpy().sum()); denom=min(tab.shape[0]-1,tab.shape[1]-1)
                v=float(np.sqrt(chi2/(n*denom))) if n and denom>0 else None
                if v is not None and np.isfinite(v): results.append({"x":clean_col(a),"y":clean_col(b),"v":round(v,4),"measure":"Cramer's V"})
            except Exception: pass
    results.sort(key=lambda x:x["v"],reverse=True)
    return results


def lasso_stats(df, target, feature_space):
    """LASSO for regression targets; L1-logistic selection for categorical targets."""
    if not target or target not in df.columns:
        return {"used":False,"reason":"Choose a valid target column first.","features":[],"selected":[],"removed":[],"numeric_used":0,"encoded_used":0}
    task,reason=infer_prediction_task(df[target])
    Xdf=feature_space.drop(columns=[target],errors="ignore").copy().replace([np.inf,-np.inf],np.nan)
    for feature, origin in (encode_features_for_models(df).get("feature_origin", {}) or {}).items():
        if origin.get("source") == str(target): Xdf=Xdf.drop(columns=[feature],errors="ignore")
    data=Xdf.copy(); data["__target__"]=df[target]; data=data.dropna(subset=["__target__"])
    if len(data)<10 or Xdf.shape[1]==0:
        return {"used":False,"reason":"At least 10 labelled rows and one predictor are required for feature selection.","features":[],"selected":[],"removed":[],"numeric_used":0,"encoded_used":0}
    Xdf=data.drop(columns="__target__").fillna(0); features=list(Xdf.columns); X=StandardScaler().fit_transform(Xdf); y=data["__target__"]
    if task=="regression":
        y=pd.to_numeric(y,errors="coerce"); valid=y.notna().to_numpy(); X=X[valid]; y=y.loc[valid]
        model=Lasso(alpha=.05,max_iter=30000).fit(X,y.to_numpy()); importance=np.abs(model.coef_); method="LASSO regression"
    elif task=="classification":
        model=LogisticRegression(penalty="l1",solver="saga",C=.5,max_iter=10000,random_state=42).fit(X,y.astype(str).to_numpy()); importance=np.abs(model.coef_).max(axis=0); method="L1-regularised logistic feature selection"
    else:
        return {"used":False,"reason":reason,"features":[],"selected":[],"removed":[],"numeric_used":0,"encoded_used":0}
    encoded_set=(set(feature_space.columns)-set(numeric_cols(df))) & set(features)
    vals=[{"feature":clean_col(c),"coef":round(float(v),6),"abs":round(float(v),6),"selected":bool(v>1e-8),"type":"Encoded categorical" if c in encoded_set else "Numerical"} for c,v in zip(features,importance)]
    vals.sort(key=lambda x:x["abs"],reverse=True); selected=[v["feature"] for v in vals if v["selected"]]
    return {"used":True,"method":method,"reason":f"{method} evaluated {len(features)} predictors: {len(features)-len(encoded_set)} numerical + {len(encoded_set)} one-hot encoded categorical features. All levels of accepted categorical columns are included.","features":vals,"selected":selected,"removed":[v["feature"] for v in vals if not v["selected"]],"numeric_used":len(features)-len(encoded_set),"encoded_used":len(encoded_set)}

def detect_domain(df):
    names = " ".join(clean_col(c).lower() for c in df.columns)
    scores = {}
    matches = {}
    for domain, words in DOMAIN_KEYWORDS.items():
        hit = [w for w in words if w in names]
        matches[domain] = hit
        scores[domain] = len(hit)

    best = max(scores, key=scores.get) if scores else "General"
    if scores.get(best, 0) == 0:
        # Secondary evidence from categorical values/column combinations.
        sample = " ".join(str(v).lower() for c in df.columns for v in df[c].dropna().head(20).tolist())
        value_hints = {
            "Healthcare": ["patient","diagnosis","disease","glucose","hospital"],
            "Education": ["student","exam","grade","class","school"],
            "Finance": ["loan","credit","bank","payment","default"],
            "Retail / Business": ["product","sales","customer","order"],
            "HR": ["employee","department","salary","job"],
            "Transportation": ["passenger","flight","fare","ticket"],
        }
        for domain, words in value_hints.items():
            score = sum(sample.count(w) for w in words)
            if score > scores.get(domain, 0):
                scores[domain] = score
                matches[domain] = [w for w in words if w in sample]
        best = max(scores, key=scores.get) if scores else "General"

    if scores.get(best, 0) == 0:
        best = "General"

    return {
        "domain": best,
        "confidence": min(98, 45 + scores.get(best, 0) * 9) if best != "General" else 35,
        "matched_signals": matches.get(best, [])[:8],
        "scores": scores,
    }

def choose_target(df, requested=None):
    if requested in df.columns:
        return requested
    priority = ["target","outcome","survived","churn","default","diagnosis","class",
                "status","label","result","category","score","marks","grade","price",
                "sales","revenue","profit","fare","salary","amount","total"]
    for key in priority:
        for c in df.columns:
            if key in clean_col(c).lower():
                return c
    candidates = [c for c in df.columns if clean_col(c).lower() not in
                  {"id","index","passengerid","record_id"} and
                  not clean_col(c).lower().endswith("_id") and
                  not clean_col(c).lower().endswith(" id")]
    numeric = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
    if numeric:
        return numeric[-1]
    return candidates[-1] if candidates else (df.columns[-1] if len(df.columns) else None)

def quality_profile(df):
    missing = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(missing.sum())
    total_cells = max(1, df.shape[0] * df.shape[1])
    numeric_count = len(numeric_cols(df))
    categorical_count = df.shape[1] - numeric_count
    constant_cols = [clean_col(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
    high_missing = [
        {"column": clean_col(c), "count": int(missing[c]), "percent": round(float(missing[c] / max(1,len(df))*100), 2)}
        for c in df.columns if missing[c] > 0
    ]
    return {
        "rows": len(df), "columns": len(df.columns),
        "missing_cells": missing_cells, "missing_columns": len(high_missing),
        "duplicate_rows": duplicate_rows, "numeric_columns": numeric_count,
        "categorical_columns": categorical_count, "constant_columns": constant_cols,
        "missing_detail": high_missing,
        "missing_percent": round(missing_cells / total_cells * 100, 2),
    }

def clean_dataset(df):
    before=quality_profile(df)
    cleaned=df.drop_duplicates().copy().reset_index(drop=True)
    for c in cleaned.columns:
        if cleaned[c].isna().any():
            if pd.api.types.is_numeric_dtype(cleaned[c]):
                med=cleaned[c].median(); cleaned[c]=cleaned[c].fillna(med if pd.notna(med) else 0)
            else:
                mode=cleaned[c].mode(dropna=True); cleaned[c]=cleaned[c].fillna(mode.iloc[0] if not mode.empty else "Unknown")
    # Conservative row-level IQR filtering only for continuous numeric columns; never class-code columns.
    continuous=[c for c in numeric_cols(cleaned) if cleaned[c].nunique(dropna=True)>15]
    if continuous and len(cleaned)>=8:
        keep=pd.Series(True,index=cleaned.index)
        for c in continuous:
            q1,q3=cleaned[c].quantile(.25),cleaned[c].quantile(.75); spread=q3-q1
            if pd.notna(spread) and spread>0: keep &= cleaned[c].between(q1-1.5*spread,q3+1.5*spread,inclusive="both")
        cleaned=cleaned.loc[keep].reset_index(drop=True)
    return cleaned,before,quality_profile(cleaned)

def iqr_stats(series):
    x = pd.to_numeric(series, errors="coerce")
    before = x.dropna()
    if before.empty:
        return {"q1":None,"q3":None,"iqr":None,"lower":None,"upper":None,"outliers":0,
                "before":[],"after":[],"median":None}
    q1, q3 = float(before.quantile(.25)), float(before.quantile(.75))
    iqr = q3 - q1
    lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
    mask = (before < lo) | (before > hi)
    normal = before[~mask]
    sample_n = min(600, len(before))
    return {
        "q1":q1,"q3":q3,"iqr":iqr,"lower":lo,"upper":hi,
        "outliers":int(mask.sum()), "median":float(before.median()),
        "before":before.head(sample_n).round(6).tolist(),
        "after":normal.head(sample_n).round(6).tolist(),
    }

def pearson_stats(df):
    nums = numeric_cols(df)
    if len(nums) < 2:
        return {"columns":[clean_col(c) for c in nums], "matrix":[], "pairs":[]}
    corr = df[nums].corr(method="pearson")
    matrix = [[None if pd.isna(v) else round(float(v),4) for v in corr.loc[a, nums]] for a in nums]
    pairs=[]
    for i,a in enumerate(nums):
        for b in nums[i+1:]:
            r=corr.loc[a,b]
            if pd.notna(r):
                pairs.append({"x":clean_col(a),"y":clean_col(b),"r":round(float(r),4)})
    pairs.sort(key=lambda z:abs(z["r"]), reverse=True)
    return {"columns":[clean_col(c) for c in nums], "matrix":matrix, "pairs":pairs[:25]}

def make_distribution(series):
    x=pd.to_numeric(series,errors="coerce").dropna()
    if len(x)>800: x=x.sample(800,random_state=4)
    return [round(float(v),6) for v in x.tolist()]



def infer_prediction_task(y):
    """Infer regression vs classification from target semantics and observed values."""
    s = y.dropna()
    if s.empty:
        return "unsupported", "The selected target has no non-missing values."
    if pd.api.types.is_datetime64_any_dtype(s):
        return "unsupported", "Date/time targets need a time-series forecasting design, not a standard tabular predictor."
    if not pd.api.types.is_numeric_dtype(s):
        return "classification", "Target contains categories/text, so this is a classification task."
    unique = int(s.nunique())
    # Integer-coded labels and small-cardinality numeric outcomes are classification.
    if unique <= 15 and (pd.api.types.is_integer_dtype(s) or unique <= 8):
        return "classification", f"Numeric target has {unique} distinct values and looks like class labels."
    return "regression", "Target is continuous/numeric, so this is a regression task."


class LassoNonZeroSelector(BaseEstimator, TransformerMixin):
    """Select nonzero LASSO coefficients; never silently restore zeroed features."""
    def __init__(self, alpha=0.05): self.alpha = alpha
    def fit(self, X, y):
        self.model_ = Lasso(alpha=self.alpha, max_iter=30000).fit(X, y)
        self.importance_ = np.abs(np.asarray(self.model_.coef_))
        self.support_ = self.importance_ > 1e-8
        if not self.support_.any():
            # Lower alpha deterministically until a genuine nonzero coefficient appears.
            for alpha in [0.01, 0.005, 0.001, 0.0005, 0.0001]:
                candidate = Lasso(alpha=alpha, max_iter=30000).fit(X, y)
                imp = np.abs(np.asarray(candidate.coef_))
                if np.any(imp > 1e-8):
                    self.model_, self.importance_, self.support_ = candidate, imp, imp > 1e-8
                    self.alpha_used_ = alpha
                    break
            else:
                raise ValueError("LASSO zeroed every feature at the tested regularisation strengths; no feature was reintroduced. Adjust the target or selection strength.")
        self.alpha_used_ = getattr(self, "alpha_used_", self.alpha)
        return self
    def transform(self, X): return np.asarray(X)[:, self.support_]
    def get_support(self): return self.support_.copy()


class L1ClassificationSelector(BaseEstimator, TransformerMixin):
    """L1 logistic selector supporting binary and multiclass targets."""
    def __init__(self, C=0.5): self.C = C
    def fit(self, X, y):
        self.model_ = LogisticRegression(penalty="l1", solver="saga", C=self.C, max_iter=10000, random_state=42).fit(X, y)
        self.importance_ = np.abs(np.asarray(self.model_.coef_)).max(axis=0)
        self.support_ = self.importance_ > 1e-8
        if not self.support_.any():
            # Reduce regularisation (increase C) to seek nonzero coefficients; never retain a zeroed feature.
            for cval in [1.0, 2.0, 5.0, 10.0]:
                candidate = LogisticRegression(penalty="l1", solver="saga", C=cval, max_iter=10000, random_state=42).fit(X, y)
                imp = np.abs(np.asarray(candidate.coef_)).max(axis=0)
                if np.any(imp > 1e-8):
                    self.model_, self.importance_, self.support_, self.C_used_ = candidate, imp, imp > 1e-8, cval
                    break
            else:
                raise ValueError("L1 selection zeroed every feature; no feature was reintroduced.")
        self.C_used_ = getattr(self, "C_used_", self.C)
        return self
    def transform(self, X): return np.asarray(X)[:, self.support_]
    def get_support(self): return self.support_.copy()


def make_prediction_pipeline(X, task, model_name="Gradient Boosting"):
    """Automatic Gradient Boosting classifier/regressor with train-fitted feature selection."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", drop=None, sparse_output=False))]), categorical))
    prep = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    if task == "regression":
        estimator = GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42)
        used = "Gradient Boosting Regressor"
        selector = ("lasso_select", LassoNonZeroSelector(alpha=0.05))
    else:
        estimator = GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42)
        used = "Gradient Boosting Classifier"
        selector = ("l1_select", L1ClassificationSelector(C=0.5))
    steps = [("preprocess", prep), ("scale_for_selection", StandardScaler()), selector, ("model", estimator)]
    return Pipeline(steps), used, numeric, categorical

def build_prediction(df, requested_target=None, model_name="Gradient Boosting"):
    # Keep original mixed-type data. Drop exact duplicate rows and missing target rows only.
    work = df.copy().drop_duplicates()
    work.columns = [str(c).strip() for c in work.columns]
    target = requested_target if requested_target in work.columns else None
    if target is None:
        # Prefer outcome-like columns across all dtypes.
        priorities = ["target", "outcome", "survived", "churn", "default", "diagnosis",
                      "class", "status", "label", "result", "category", "sales", "revenue",
                      "price", "score", "marks", "grade", "profit", "fare"]
        for key in priorities:
            found = [c for c in work.columns if key in str(c).lower()]
            if found:
                target = found[0]
                break
        if target is None:
            eligible = [c for c in work.columns if not str(c).lower().endswith("id")
                        and str(c).lower() not in {"id", "index"}]
            target = eligible[-1] if eligible else (work.columns[-1] if len(work.columns) else None)
    if target is None:
        return {"available": False, "reason": "No target column is available."}
    task, task_reason = infer_prediction_task(work[target])
    model_name = "Gradient Boosting"
    requested_model = model_name
    if task == "unsupported":
        return {"available": False, "target": target, "reason": task_reason, "task": task}
    # Exclude identifier-like predictors and date columns that have not been engineered.
    drop_reasons = {}
    predictors = []
    for c in work.columns:
        if c == target: 
            continue
        s = work[c]
        name = str(c).strip().lower()
        nunique = int(s.nunique(dropna=True))
        ratio = nunique / max(1, len(work))
        if name in {"id", "index", "rowid", "record_id"} or name.endswith("_id") or name.endswith(" id"):
            drop_reasons[str(c)] = "Identifier-style column name; likely identifies records rather than generalizable patterns."
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            drop_reasons[str(c)] = "Date/time column needs explicit time features or a time-series design; raw timestamps are not passed directly."
            continue
        # Parse dates only if nearly all nonmissing values parse as dates.
        if not pd.api.types.is_numeric_dtype(s) and len(s.dropna()) >= 5:
            parsed = pd.to_datetime(s.dropna(), errors="coerce")
            if parsed.notna().mean() > .95 and any(ch in name for ch in ["date", "time", "timestamp"]):
                drop_reasons[str(c)] = "Date/time-like column excluded from tabular model until decomposed into calendar features."
                continue
        if nunique >= 100 and ratio >= .85:
            drop_reasons[str(c)] = f"Near-unique values ({nunique}/{len(work)}); likely high-cardinality identifier-like data with overfitting risk."
            continue
        if not pd.api.types.is_numeric_dtype(s) and nunique > 30:
            drop_reasons[str(c)] = f"{nunique} categories exceeds the one-hot limit of 30. The whole column is excluded; no frequency encoding or partial one-hot encoding is used."
            continue
        predictors.append(c)
    if not predictors:
        return {"available": False, "target": target, "task": task, "reason": "No suitable predictor columns remained after data-based checks.", "excluded": drop_reasons}
    model_data = work[predictors + [target]].copy()
    model_data = model_data.loc[model_data[target].notna()]
    if len(model_data) < 12:
        return {"available": False, "target": target, "task": task, "reason": f"Only {len(model_data)} labelled rows are available. At least 12 are required for a basic train/test evaluation.", "excluded": drop_reasons}
    y = model_data[target]
    X = model_data[predictors].copy()
    # Numeric target values are made numeric when regression.
    if task == "regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
    if len(y) < 12:
        return {"available": False, "target": target, "task": task, "reason": "Too few usable labelled rows remain after target validation.", "excluded": drop_reasons}
    if task == "classification":
        counts = y.astype(str).value_counts()
        if len(counts) < 2:
            return {"available": False, "target": target, "task": task, "reason": "Classification requires at least two target classes.", "excluded": drop_reasons}
        stratify = y if counts.min() >= 2 else None
        if counts.min() < 2:
            return {"available": False, "target": target, "task": task, "reason": "At least one target class has fewer than two examples, so a reliable train/test classification split is not possible.", "excluded": drop_reasons}
    else:
        stratify = None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=max(0.2, min(0.3, 5 / len(y))), random_state=42, stratify=stratify
        )
        model, used, numeric, categorical = make_prediction_pipeline(X_train, task, model_name)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        if task == "regression":
            metrics = {
                "mae": round(float(mean_absolute_error(y_test, pred)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
                "r2": round(float(r2_score(y_test, pred)), 4) if len(y_test) >= 2 else None
            }
            actual_pred = [{"actual": round(float(a), 5), "predicted": round(float(b), 5)}
                           for a,b in list(zip(y_test.tolist(), pred.tolist()))[:100]]
            class_labels, cm = [], []
        else:
            classifier = model.named_steps["model"]
            if isinstance(classifier, Pipeline):
                classifier = classifier.steps[-1][1]
            labels = list(classifier.classes_) if hasattr(classifier, "classes_") else list(pd.Series(y).dropna().unique())
            # Keep original labels where possible, stringify for JSON.
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "f1_weighted": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4)
            }
            class_labels = [str(x) for x in labels]
            cm = confusion_matrix(y_test, pred, labels=labels).tolist()
            actual_pred = [{"actual": str(a), "predicted": str(b)} for a,b in list(zip(y_test.tolist(), pred.tolist()))[:100]]
        model_id = uuid.uuid4().hex
        # Refit on all labelled data after holding out the test split for honest evaluation.
        final_model, final_used, _, _ = make_prediction_pipeline(X, task, model_name)
        final_model.fit(X, y)
        selector_key = "lasso_select" if task == "regression" else "l1_select"
        selector = final_model.named_steps[selector_key]
        transformed_names = list(final_model.named_steps["preprocess"].get_feature_names_out())
        support = np.asarray(selector.support_, dtype=bool)
        selected_feature_names = [str(name) for name, keep in zip(transformed_names, support) if keep]
        zeroed_feature_names = [str(name) for name, keep in zip(transformed_names, support) if not keep]
        MODEL_STORE[model_id] = {"model": final_model, "target": str(target), "task": task,
                                 "predictors": predictors, "feature_types": {
                                     str(c): ("numerical" if pd.api.types.is_numeric_dtype(work[c]) else "categorical")
                                     for c in predictors
                                 }, "model_name": final_used, "classes": list(
                                     getattr(
                                         final_model.named_steps["model"],
                                         "classes_", []))}
        # Input schema with useful sample defaults, including categories and numerical medians.
        fields = []
        # Only expose original source columns that contribute at least one retained transformed feature.
        retained_sources = set()
        for name in selected_feature_names:
            for c in predictors:
                if name == str(c) or name.startswith(str(c) + "_") or name.startswith(str(c) + " = "):
                    retained_sources.add(c)
        for c in predictors:
            if c not in retained_sources:
                continue
            s = work[c]
            if pd.api.types.is_numeric_dtype(s):
                val = pd.to_numeric(s, errors="coerce").median()
                default = "" if pd.isna(val) else str(round(float(val), 5))
                fields.append({"name": str(c), "type": "number", "default": default,
                               "choices": [], "feature_type": "numerical"})
            else:
                vals = [str(v) for v in s.dropna().astype(str).value_counts().head(50).index.tolist()]
                mode = str(s.dropna().mode().iloc[0]) if not s.dropna().mode().empty else ""
                fields.append({"name": str(c), "type": "select" if 0 < len(vals) <= 50 else "text",
                               "default": mode, "choices": vals if 0 < len(vals) <= 50 else [],
                               "feature_type": "categorical"})
        compatibility_note = None
        return {
            "available": True, "model_id": model_id, "target": str(target), "task": task,
            "task_reason": task_reason, "model": used, "metrics": metrics,
            "compatibility_note": compatibility_note,
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "rows_used": int(len(y)), "features_used": len(selected_feature_names),
            "retained_source_columns": [str(c) for c in predictors if c in retained_sources],
            "original_predictors": len(predictors), "transformed_features_before_selection": len(transformed_names),
            "selected_features": selected_feature_names, "zeroed_features": zeroed_feature_names,
            "numeric_features": len(numeric), "categorical_features": len(categorical),
            "feature_fields": fields, "excluded": drop_reasons,
            "actual_predicted": actual_pred, "class_labels": class_labels, "confusion_matrix": cm,
            "target_classes": [str(x) for x in y.value_counts().index.tolist()[:30]] if task == "classification" else [],
            "notes": [
                "Preprocessing is fitted on training data for evaluation; the final prediction model is then refitted on all labelled rows.",
                "Categorical predictors are imputed and one-hot encoded; unseen categories at prediction time are safely ignored.",
                (f"LASSO selected {len(selected_feature_names)} of {len(transformed_names)} transformed features for regression. Zero-coefficient features were removed before the final estimator; examples removed: {', '.join(zeroed_feature_names[:12]) or 'none'}."
                 if task == "regression" else
                 f"L1-regularised logistic selection selected {len(selected_feature_names)} of {len(transformed_names)} transformed features for classification. Zero-coefficient features were removed before the final estimator; examples removed: {', '.join(zeroed_feature_names[:12]) or 'none'}."),
                "Evaluation is from a held-out test split, not training accuracy.",
                f"Only retained transformed features enter Gradient Boosting. New-record inputs are limited to retained source columns: {', '.join([str(c) for c in predictors if c in retained_sources]) or 'none'}."
            ]
        }
    except Exception as e:
        return {"available": False, "target": str(target), "task": task,
                "reason": f"Model could not be trained on this dataset: {type(e).__name__}: {e}",
                "excluded": drop_reasons}



def build_analysis(df, target_request=None, domain_request="Auto-detect"):
    detected=detect_domain(df)
    domain=domain_request if domain_request and domain_request!="Auto-detect" else detected["domain"]
    cleaned,before,after=clean_dataset(df)
    target=choose_target(cleaned,target_request)
    nums=numeric_cols(cleaned)

    iqr={clean_col(c):iqr_stats(df[c]) for c in nums if c in df.columns}

    # Pearson is numeric-only for readability; categorical associations are summarized separately.
    encoding = encode_features_for_models(cleaned)
    pearson_frame, pearson_encoded, pearson_skipped = build_full_pearson_frame(cleaned)
    if target is not None and target in pearson_frame.columns and infer_prediction_task(cleaned[target])[0] == "classification":
        # Integer-coded class labels are not treated as continuous Pearson measurements.
        pearson_frame = pearson_frame.drop(columns=[target])
    combined_pearson = pearson_from_frame(pearson_frame, pearson_encoded)
    combined_pearson["skipped_columns"] = pearson_skipped
    combined_pearson["categorical_pairs"] = categorical_associations(cleaned)
    lasso=lasso_stats(cleaned,target,encoding["combined"])

    # Lightweight readiness summary for the UI. Actual training happens only
    # when the user opens Prediction Studio and clicks Train & Evaluate.
    if target is not None and target in cleaned.columns:
        pred_task, pred_reason = infer_prediction_task(cleaned[target])
        prediction = {
            "available": pred_task != "unsupported" and len(cleaned) >= 12,
            "target": str(target),
            "task": pred_task,
            "reason": pred_reason if len(cleaned) >= 12 else "At least 12 rows are needed for a basic train/test evaluation."
        }
    else:
        prediction = {"available": False, "reason": "No suitable target column was detected."}

    excluded=[]
    for item in encoding["skipped"]:
        excluded.append({"feature": item["column"], "reason": item["reason"]})

    return {
        "domain":{"selected":domain,"detected":detected["domain"],"confidence":detected["confidence"],
                  "signals":detected["matched_signals"],"scores":detected["scores"],
                  "justification":(
                      f"The domain was detected from dataset column/value signals. "
                      f"Detected category: {detected['domain']}."
                      if detected["domain"]!="General" else
                      "No strong domain-specific signal was found, so the dataset is classified as General."
                  )},
        "file_name":None,
        "dataset":{"rows":len(cleaned),"columns":len(cleaned.columns),
                   "numeric":len(nums),"categorical":len(cleaned.columns)-len(nums),
                   "column_names":[clean_col(c) for c in cleaned.columns],
                   "target":clean_col(target) if target is not None else None},
        "quality":{"before":before,"after":after,
                   "rows_removed":before["rows"]-after["rows"],
                   "missing_filled":before["missing_cells"]-after["missing_cells"],
                   "duplicate_removed":before["duplicate_rows"]-after["duplicate_rows"],
                   "iqr_rows_removed":max(0, before["rows"]-after["rows"]-before["duplicate_rows"])},
        "iqr":iqr,"pearson":combined_pearson,"lasso":lasso,"prediction":prediction,
        "encoding":{
            "categorical_columns":encoding["categorical_columns"],
            "numeric_columns":encoding["numeric_columns"],
            "summaries":encoding["summaries"],
            "encoded_columns":encoding["encoded_columns"],
            "encoded_count":encoding["encoded_count"],
            "skipped":encoding["skipped"],
            "feature_origin":encoding["feature_origin"],
            "model_note": "LASSO/L1 feature selection receives numerical predictors plus every one-hot level from accepted categorical predictors. Pearson remains numeric-only for readability; categories are not individually expanded in Pearson.",
            "pearson_note": "Pearson is calculated only between numerical columns. Categorical columns stay grouped in Categorical Analysis; category-to-category association is reported separately using Cramer's V where valid."
        },
        "excluded_features":excluded,
        "distribution":make_distribution(cleaned[target]) if target is not None else [],
        "strongest_correlations":combined_pearson["pairs"][:5],
        "algorithms":["IQR","One-Hot Encoding","Pearson","LASSO","Gradient Boosting"]
    }

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify({"status":"ok","algorithms":["IQR","One-Hot Encoding","Pearson","LASSO","Gradient Boosting"]})


def read_uploaded_csv(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError("Please select a CSV file.")
    if not file_storage.filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported.")
    raw = file_storage.read()
    last_error = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(BytesIO(raw), encoding=enc)
            if frame.empty:
                raise ValueError("The uploaded CSV has no data rows.")
            frame.columns = [str(c).strip() for c in frame.columns]
            return frame
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not read CSV: {last_error}")


@app.route("/api/target-info", methods=["POST"])
def target_info():
    try:
        frame = read_uploaded_csv(request.files.get("file"))
        target = (request.form.get("target") or "").strip()
        if target not in frame.columns:
            return jsonify({"error": "Choose a valid target column."}), 400
        task, reason = infer_prediction_task(frame[target])
        return jsonify({"target": target, "task": task, "reason": reason})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/train", methods=["POST"])
def train_prediction():
    try:
        frame = read_uploaded_csv(request.files.get("file"))
        target = (request.form.get("target") or "").strip() or None
        model_name = (request.form.get("model") or "Gradient Boosting").strip()
        result = build_prediction(frame, target, model_name)
        if not result.get("available"):
            return jsonify(result), 422
        return jsonify(result)
    except Exception as exc:
        app.logger.exception("Prediction model training failed")
        return jsonify({"available": False, "error": f"{type(exc).__name__}: {exc}", "reason": str(exc)}), 400


@app.route("/api/predict", methods=["POST"])
def predict_new_record():
    try:
        payload = request.get_json(silent=True) or {}
        model_id = payload.get("model_id")
        stored = MODEL_STORE.get(model_id)
        if not stored:
            return jsonify({"error": "This trained model is no longer available. Please train the model again."}), 404
        values = payload.get("values") or {}
        row = {}
        for col in stored["predictors"]:
            val = values.get(str(col), "")
            if stored["feature_types"][str(col)] == "numerical":
                if val is None or str(val).strip() == "":
                    row[col] = np.nan
                else:
                    try:
                        row[col] = float(val)
                    except (TypeError, ValueError):
                        return jsonify({"error": f"'{col}' must be a number."}), 400
            else:
                row[col] = np.nan if val is None or str(val).strip() == "" else str(val)
        new_frame = pd.DataFrame([row], columns=stored["predictors"])
        model = stored["model"]
        predicted = model.predict(new_frame)[0]
        task = stored["task"]
        probabilities = None
        if task == "classification" and hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(new_frame)[0]
                classes = getattr(model, "classes_", None)
                if classes is None:
                    final_estimator = model.named_steps.get("model")
                    classes = getattr(final_estimator, "classes_", [])
                probabilities = [{"class": str(label), "probability": float(prob)}
                                 for label, prob in zip(classes, probs)]
                probabilities.sort(key=lambda item: item["probability"], reverse=True)
            except Exception:
                probabilities = None
        display = str(predicted) if task == "classification" else f"{float(predicted):,.5g}"
        return jsonify({"target": stored["target"], "task": task, "model": stored["model_name"],
                        "prediction": str(predicted) if task == "classification" else float(predicted),
                        "display": display, "probabilities": probabilities})
    except Exception as exc:
        app.logger.exception("New-record prediction failed")
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 400


@app.route("/api/analyze",methods=["POST"])
def analyze():
    try:
        f=request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error":"Please select a CSV file."}),400
        if not f.filename.lower().endswith(".csv"):
            return jsonify({"error":"Only CSV files are supported."}),400
        raw=f.read()
        df=None
        last=None
        for enc in ("utf-8-sig","utf-8","cp1252","latin1"):
            try:
                df=pd.read_csv(BytesIO(raw),encoding=enc)
                break
            except Exception as e:
                last=e
        if df is None:
            raise ValueError(f"Could not read CSV: {last}")
        if df.empty:
            raise ValueError("The uploaded CSV is empty.")
        result=build_analysis(df,request.form.get("target") or None,request.form.get("domain") or "Auto-detect")
        result["file_name"]=f.filename
        return jsonify(result)
    except Exception as e:
        return jsonify({"error":f"{type(e).__name__}: {e}","trace":traceback.format_exc()}),500

if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000,debug=True)
