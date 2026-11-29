"""mPower: predict Parkinson's severity (self-reported MDS-UPDRS Part II) from
smartphone voice, tapping and walking-at-rest recordings.

    python src/mpower_train_severity.py

Inputs : D:/mpower/features/{voice,tapping,walking}_features.csv  (mpower_extract_features.py)
         D:/mpower/MDS-UPDRS_Survey.csv, C:/SynapseData/Demographics_Survey.csv
Outputs: report/mpower_severity_results.csv      (all models x feature sets, CV metrics)
         report/mpower_severity_comparison.png   (bar chart)
         report/mpower_severity_shap.png         (top features of the best fusion model)
         D:/mpower/features/person_table.csv     (one row per person, for reuse)

Design (why):
* Target   = sum of the 10 Part II items in mPower (range 0-40). Most people (1,871 of
             2,024) answered the survey once, so severity is predicted per person, not
             per month; people with several surveys get their mean score.
* Rows     = one per person with Parkinson's (professional-diagnosis == True): the
             median of each feature over all of that person's recordings (+ IQR for the
             small tapping/walking sets, which captures day-to-day variability).
* Testing  = 5-fold cross-validation repeated 5 times; every person sits in exactly one
             fold, so the model is always scored on people it has never seen.
* Baselines= "always predict the training mean" and "age/sex/years-since-diagnosis
             only", so we can see whether the sensors add anything beyond demographics.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

FEAT_DIR = r"D:\mpower\features"
UPDRS = r"D:\mpower\MDS-UPDRS_Survey.csv"
DEMO = r"C:\SynapseData\Demographics_Survey.csv"
REPORT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report")
PART2 = ["MDS-UPDRS2.1", "MDS-UPDRS2.4", "MDS-UPDRS2.5", "MDS-UPDRS2.6", "MDS-UPDRS2.7",
         "MDS-UPDRS2.8", "MDS-UPDRS2.9", "MDS-UPDRS2.10", "MDS-UPDRS2.12", "MDS-UPDRS2.13"]
DEMO_COLS = ["age", "male", "years_since_dx", "on_meds"]
SEEDS = [0, 1, 2, 3, 4]
N_FOLDS = 5
MIN_PEOPLE = 40


# ----------------------------------------------------------------------------- data
def load_people():
    u = pd.read_csv(UPDRS)
    u = u[u[PART2].notna().all(axis=1)].copy()
    u["part2"] = u[PART2].sum(axis=1)
    u["survey_year"] = pd.to_datetime(u.createdOn, unit="ms").dt.year
    y = u.groupby("healthCode").agg(part2=("part2", "mean"), n_surveys=("part2", "size"),
                                     survey_year=("survey_year", "first"))

    d = pd.read_csv(DEMO).drop_duplicates("healthCode").set_index("healthCode")
    d = d[d["professional-diagnosis"].astype(str).str.lower() == "true"]
    demo = pd.DataFrame(index=d.index)
    demo["age"] = pd.to_numeric(d.age, errors="coerce")
    demo["male"] = (d.gender == "Male").astype(float).where(d.gender.isin(["Male", "Female"]))
    demo["dx_year"] = pd.to_numeric(d["diagnosis-year"], errors="coerce")
    demo["on_meds"] = pd.to_numeric(d["medication-start-year"], errors="coerce").gt(0).astype(float)
    people = demo.join(y, how="inner")
    people["years_since_dx"] = (people.survey_year - people.dx_year).where(lambda s: s.between(0, 60))
    return people[DEMO_COLS + ["part2", "n_surveys"]]


def person_features(modality, with_iqr):
    p = os.path.join(FEAT_DIR, f"{modality}_features.csv")
    if not os.path.exists(p):
        return None
    f = pd.read_csv(p, low_memory=False)
    f = f[f.error.fillna("") == ""]
    if "usable" in f:
        f = f[f.usable == 1]
    f["after_meds"] = f.medTimepoint.astype(str).str.startswith("Just after").astype(float)
    drop = {"recordId", "healthCode", "createdOn", "medTimepoint", "dx", "error", "usable",
            "duration_raw", "duration_voiced", "rest_duration", "tap_duration"}
    cols = [c for c in f.columns if c not in drop and pd.api.types.is_numeric_dtype(f[c])]
    g = f.groupby("healthCode")[cols]
    out = g.median().add_prefix(f"{modality[:4]}__")
    if with_iqr:
        iqr = (g.quantile(0.75) - g.quantile(0.25)).drop(columns=["after_meds"])
        out = out.join(iqr.add_prefix(f"{modality[:4]}_iqr__"))
    out[f"{modality[:4]}__n_rec"] = g.size()
    return out


# ----------------------------------------------------------------------------- models
def models():
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return {
        "Ridge": make_pipeline(clone(imp), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30))),
        "RandomForest": make_pipeline(clone(imp), RandomForestRegressor(
            n_estimators=500, min_samples_leaf=5, max_features=0.3, n_jobs=-1, random_state=0)),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
                                colsample_bytree=0.5, min_child_weight=5, reg_lambda=2.0,
                                n_jobs=-1, random_state=0),
        # clip scaled inputs to +-5 SD: one extreme value in an unseen person otherwise
        # makes the network extrapolate to absurd predictions (seen on PPMI: MAE 690)
        "MLP": make_pipeline(clone(imp), StandardScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -5, "a_max": 5}), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=1e-3, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, random_state=0)),
    }


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p), "Pearson_r": stats.pearsonr(y, p)[0] if np.std(p) > 0 else 0.0,
            "Spearman_rho": stats.spearmanr(y, p)[0] if np.std(p) > 0 else 0.0}


def cv_predict(model, X, y, seed):
    """Out-of-fold predictions; model=None means 'predict the training mean'."""
    pred = np.zeros(len(y))
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=seed).split(X):
        if model is None:
            pred[te] = y[tr].mean()
        else:
            m = clone(model).fit(X.iloc[tr], y[tr])
            pred[te] = m.predict(X.iloc[te])
    return pred


def late_fusion_predict(blocks, demo, y, seed):
    """Train one XGBoost per modality (+ demographics), average the available predictions."""
    pred = np.zeros(len(y))
    base = models()["XGBoost"]
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=seed).split(demo):
        votes = []
        for X in blocks + [demo]:
            has = X.notna().any(axis=1).to_numpy()
            tr_ok = tr[has[tr]]
            if len(tr_ok) < MIN_PEOPLE:
                continue
            m = clone(base).fit(X.iloc[tr_ok], y[tr_ok])
            v = np.full(len(te), np.nan)
            v[has[te]] = m.predict(X.iloc[te][has[te]])
            votes.append(v)
        pred[te] = np.nanmean(np.vstack(votes), axis=0)
    return pred


def evaluate(name, X, y, rows, n_mod):
    print(f"\n== {name}: {len(y)} people, {X.shape[1]} features", flush=True)
    for mname, model in [("Mean baseline", None)] + list(models().items()):
        runs = [metrics(y, cv_predict(model, X, y, s)) for s in SEEDS]
        r = pd.DataFrame(runs)
        row = {"feature_set": name, "model": mname, "n_people": len(y), "n_features": X.shape[1],
               "n_modalities": n_mod}
        for k in r:
            row[k] = r[k].mean()
            row[k + "_sd"] = r[k].std()
        rows.append(row)
        print(f"   {mname:14s} MAE {row['MAE']:.2f}  R2 {row['R2']:+.3f}  r {row['Pearson_r']:.3f}", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    people = load_people()
    y_all = people.part2
    print(f"people with Parkinson's + complete Part II survey: {len(people)} "
          f"(score mean {y_all.mean():.1f}, sd {y_all.std():.1f}, range {y_all.min():.0f}-{y_all.max():.0f})")

    blocks = {}
    for mod, iqr in (("voice", False), ("tapping", True), ("walking", True)):
        f = person_features(mod, iqr)
        if f is None:
            continue
        n = f.index.isin(people.index).sum()
        print(f"{mod:8s}: {n} labelled people, {f.shape[1]} features")
        if n >= MIN_PEOPLE:
            blocks[mod] = f.reindex(people.index)
        else:
            print(f"          skipped (fewer than {MIN_PEOPLE} people)")
    demo = people[DEMO_COLS]
    rows = []

    # 1) each modality alone, then with demographics; same people for a fair comparison
    for mod, F in blocks.items():
        has = F.notna().any(axis=1)
        y = y_all[has].to_numpy()
        evaluate("Demographics only", demo[has], y, rows, 0)
        rows[-5:] = [dict(r, feature_set=f"Demographics only ({mod} people)") for r in rows[-5:]]
        evaluate(f"{mod.capitalize()} only", F[has], y, rows, 1)
        evaluate(f"{mod.capitalize()} + demographics", F[has].join(demo[has]), y, rows, 1)

    # 2) fusion over everyone who has at least one modality
    any_mod = pd.concat(blocks.values(), axis=1).notna().any(axis=1)
    y = y_all[any_mod].to_numpy()
    early = pd.concat([b[any_mod] for b in blocks.values()] + [demo[any_mod]], axis=1)
    evaluate("Demographics only (fusion people)", demo[any_mod], y, rows, 0)
    evaluate("Early fusion (all modalities + demo)", early, y, rows, len(blocks))
    runs = [metrics(y, late_fusion_predict([b[any_mod] for b in blocks.values()], demo[any_mod], y, s))
            for s in SEEDS]
    r = pd.DataFrame(runs)
    row = {"feature_set": "Late fusion (per-modality XGBoost, averaged)", "model": "XGBoost x modalities",
           "n_people": len(y), "n_features": early.shape[1], "n_modalities": len(blocks)}
    for k in r:
        row[k], row[k + "_sd"] = r[k].mean(), r[k].std()
    rows.append(row)
    print(f"\n== Late fusion: MAE {row['MAE']:.2f}  R2 {row['R2']:+.3f}  r {row['Pearson_r']:.3f}")

    res = pd.DataFrame(rows)
    os.makedirs(REPORT, exist_ok=True)
    res.round(4).to_csv(os.path.join(REPORT, "mpower_severity_results.csv"), index=False)
    pd.concat([people] + list(blocks.values()), axis=1).to_csv(os.path.join(FEAT_DIR, "person_table.csv"))

    # ---- chart: best model per feature set
    best = res.loc[res.groupby("feature_set").R2.idxmax()].sort_values("R2")
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(best) + 1.5))
    ax.barh(best.feature_set + "  [" + best.model + "]", best.R2, xerr=best.R2_sd, color="#4C72B0")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("R² (5×5-fold CV, people never seen in training)")
    ax.set_title("mPower: predicting self-reported MDS-UPDRS Part II (0–40)")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "mpower_severity_comparison.png"), dpi=150)

    # ---- SHAP on early-fusion XGBoost
    try:
        import shap
        m = clone(models()["XGBoost"]).fit(early, y)
        sv = shap.TreeExplainer(m).shap_values(early)
        plt.figure()
        shap.summary_plot(sv, early, max_display=20, show=False)
        plt.title("Early fusion XGBoost – top features")
        plt.tight_layout()
        plt.savefig(os.path.join(REPORT, "mpower_severity_shap.png"), dpi=150)
    except Exception as e:
        print("SHAP skipped:", e)

    print("\nBest per feature set:")
    print(best[["feature_set", "model", "n_people", "MAE", "R2", "Pearson_r"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
