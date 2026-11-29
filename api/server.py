"""REST API for the NeuroTrace Parkinson's progression app (React front end in neurotrace/).

    .venv\\Scripts\\python -m uvicorn api.server:app --port 8000      (from the project root)

Dev : the Vite dev server (npm run dev in neurotrace/) proxies /api and /report here.
Prod: `npm run build` in neurotrace/, then this server also serves neurotrace/dist at /.

One model per prediction
------------------------
Every forecast is answered by the model that scored best on the 583 held-out PPMI test
patients for that exact question and input situation (report/model_routing.csv, written by
src/evaluate_model_routing.py):

    target           visit history (portal, multi-visit CSV)   single visit (form, one-row CSV)
    +12 m UPDRS III  Tabular XGBoost                           Tabular XGBoost
    +24 m UPDRS III  Intermediate Fusion                       Tabular XGBoost
    rapid worsening  Tabular XGBoost classifier                Tabular XGBoost classifier

Sequence models lose their advantage without a visit history, which is why the 24-month
winner changes with the input.
"""
import math
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evaluate_model_routing import SEQ_MODELS, apply_prep, fit_prep, load_seq, run_seq  # noqa: E402
from train_fusion_models import ALL_FEATURE_COLS                                          # noqa: E402
from train_model1_xgboost import FEATURE_COLS as XGB_COLS                                 # noqa: E402

PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS = os.path.join(ROOT, "models")
REPORT = os.path.join(ROOT, "report")
DIST = os.path.join(ROOT, "neurotrace", "dist")

PD_COHORT = "Parkinson's Disease"
TARGETS = ("12m", "24m", "rapid")
VISIT_COLS = ["visit_date", "elapsed_months_bl", "NP3TOT", "nhy_stage", "ledd", "pd_state_on",
              "np3_tremor", "np3_rigidity", "np3_bradykinesia", "np3_axial", "moca_total",
              "datscan_putamen_sbr", "np2_total"]

app = FastAPI(title="NeuroTrace API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://localhost:5174"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


# ----------------------------------------------------------------------------- helpers
def clean(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python, timestamps -> ISO date."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(v).date().isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def records(df):
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def read_csv(name):
    p = os.path.join(REPORT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


# MDS-UPDRS Part III severity cut-offs (Martínez-Martín et al., 2015): mild ≤32, moderate 33–58, severe ≥59
def severity_band(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return "Mild" if v <= 32 else "Moderate" if v <= 58 else "Severe"


# ----------------------------------------------------------------------------- model routing
@lru_cache(maxsize=1)
def routing():
    """(input, target) -> winning model with its held-out test scores."""
    df = read_csv("model_routing.csv")
    if df is None:
        raise RuntimeError("report/model_routing.csv is missing: run `python src/evaluate_model_routing.py`")
    out = {}
    for r in df[df.best].itertuples():
        out[(r.input, r.target)] = {"model": r.model, "label": r.label, "mae": clean(r.mae),
                                    "rmse": clean(r.rmse), "auc": clean(r.auc), "n": int(r.n)}
    return out


@lru_cache(maxsize=1)
def artifacts():
    test_tab = pd.read_parquet(os.path.join(PROCESSED, "test_tabular_latest.parquet"))
    train_tab = pd.read_parquet(os.path.join(PROCESSED, "train_tabular_latest.parquet"))
    test_long = pd.read_parquet(os.path.join(PROCESSED, "test_longitudinal.parquet"))
    train_long = pd.read_parquet(os.path.join(PROCESSED, "train_longitudinal.parquet"))

    xg = {}
    for k in ("12m", "24m"):
        r = xgb.XGBRegressor()
        r.load_model(os.path.join(MODELS, f"model1_xgboost_{k}.json"))
        xg[k] = r
    c = xgb.XGBClassifier()
    c.load_model(os.path.join(MODELS, "model1_xgboost_classifier.json"))
    xg["rapid"] = c

    # only the sequence models that actually win a route are loaded
    seq = {}
    for route in routing().values():
        k = route["model"]
        if k in SEQ_MODELS and k not in seq:
            cols = SEQ_MODELS[k][3]
            med, sc = fit_prep(train_long, cols)
            seq[k] = {"model": load_seq(k), "cols": cols, "med": med, "sc": sc}

    # reference pool for "similar patients": training PD patients with a known 12-month outcome
    ref = train_tab[(train_tab.COHORT_DEFINITION == PD_COHORT) & train_tab.target_np3tot_12m.notna()].copy()
    return {"tab": test_tab, "long": test_long, "xgb": xg, "seq": seq, "ref": ref,
            "n_visits": test_long.PATNO.value_counts()}


def forecast(xgb_row: pd.DataFrame, visits: pd.DataFrame) -> dict:
    """Route each target to its best model.

    xgb_row : 1-row frame of XGB_COLS (the latest visit).
    visits  : the patient's raw visits (oldest first), columns ⊇ the sequence models' features,
              plus PATNO and visit_date.
    """
    a = artifacts()
    situation = "history" if len(visits) > 1 else "single_visit"
    cur = float(xgb_row.NP3TOT.iloc[0])
    seq_cache, attention = {}, None

    def seq_pred(key):
        nonlocal attention
        if key not in seq_cache:
            s = a["seq"][key]
            prepped = apply_prep(visits, s["cols"], s["med"], s["sc"])
            seq_cache[key] = run_seq(s["model"], prepped, s["cols"])
            if attention is None and seq_cache[key][3] is not None:
                attention = {"model": SEQ_MODELS[key][0], "weights": [clean(w) for w in seq_cache[key][3]]}
        return seq_cache[key]

    out = {"situation": situation}
    for t, idx in (("12m", 0), ("24m", 1)):
        r = routing()[(situation, t)]
        p = float(a["xgb"][t].predict(xgb_row)[0]) if r["model"] == "xgboost" else seq_pred(r["model"])[idx]
        rmse = r["rmse"]
        out[f"h{t[:2]}"] = {"pred": p, "low": max(0.0, p - 1.96 * rmse) if rmse else None,
                            "high": p + 1.96 * rmse if rmse else None, "change": p - cur, "band": severity_band(p),
                            "model": r["model"], "label": r["label"], "mae": r["mae"], "rmse": rmse}
    r = routing()[(situation, "rapid")]
    prob = (float(a["xgb"]["rapid"].predict_proba(xgb_row)[0, 1]) if r["model"] == "xgboost"
            else seq_pred(r["model"])[2])
    out["rapid"] = {"prob": prob, "model": r["model"], "label": r["label"], "auc": r["auc"]}
    out["current"] = {"np3": cur, "band": severity_band(cur)}
    out["attention"] = attention
    return out


# ============================================================================ form schema
FIELDS = [
    # key, label, group, unit, min, max, step, required, help
    ("NP3TOT", "MDS-UPDRS III (doctor exam)", "Key", "0–132", 0, 132, 1, True, "Clinician-rated motor examination"),
    ("np2_total", "MDS-UPDRS II (daily living)", "Key", "0–52", 0, 52, 1, False, None),
    ("age_at_visit", "Age", "Key", "years", 30, 95, 1, False, None),
    ("moca_total", "MoCA", "Key", "0–30", 0, 30, 1, False, "Cognition"),
    ("datscan_putamen_sbr", "DaTscan putamen SBR", "Key", None, 0, 4, 0.01, False, None),
    ("nhy_stage", "Hoehn & Yahr stage", "Key", None, 0, 5, 1, False, "choice:0=0,1=1,2=2,3=3,4=4,5=5"),
    ("is_male", "Sex", "Key", None, 0, 1, 1, False, "choice:Female=0,Male=1"),
    ("saa_positive", "α-synuclein SAA", "Key", None, 0, 1, 1, False, "choice:Negative=0,Positive=1"),
    ("education_years", "Education", "Patient", "years", 0, 30, 1, False, None),
    ("np3_tremor", "Tremor sub-score", "Motor exam", "pts", 0, 40, 1, False, "Items 3.15–3.18"),
    ("np3_rigidity", "Rigidity sub-score", "Motor exam", "0–20", 0, 20, 1, False, "Item 3.3"),
    ("np3_bradykinesia", "Bradykinesia sub-score", "Motor exam", "pts", 0, 60, 1, False, "Items 3.2, 3.4–3.8, 3.14"),
    ("np3_axial", "Axial / gait sub-score", "Motor exam", "pts", 0, 30, 1, False, "Items 3.1, 3.9–3.13"),
    ("dyskinesia_present", "Dyskinesia present", "Motor exam", None, 0, 1, 1, False, "choice:No=0,Yes=1"),
    ("ledd", "Levodopa equivalent daily dose", "Medication", "mg/day", 0, 4000, 10, False, "0 if untreated"),
    ("med_state", "Medication state at exam", "Medication", None, 0, 2, 1, False, "choice:Untreated=0,ON=1,OFF=2"),
    ("hr_post_med", "Hours since last dose", "Medication", "h", 0, 48, 0.5, False, None),
    ("np1_total", "MDS-UPDRS I (non-motor)", "Non-motor", "0–52", 0, 52, 1, False, None),
    ("np4_total", "MDS-UPDRS IV (complications)", "Non-motor", "0–24", 0, 24, 1, False, None),
    ("schwab_england_pct", "Schwab & England ADL", "Non-motor", "%", 0, 100, 5, False, None),
    ("scopa_aut_total", "SCOPA-AUT", "Non-motor", "0–69", 0, 69, 1, False, "Autonomic symptoms"),
    ("gds_total", "Geriatric Depression Scale", "Non-motor", "0–15", 0, 15, 1, False, None),
    ("ess_total", "Epworth Sleepiness Scale", "Non-motor", "0–24", 0, 24, 1, False, None),
    ("rbd_total", "RBD questionnaire", "Non-motor", "0–13", 0, 13, 1, False, None),
    ("upsit_total", "UPSIT smell test", "Non-motor", "0–40", 0, 40, 1, False, None),
    ("datscan_caudate_sbr", "DaTscan caudate SBR", "Imaging & biofluids", None, 0, 4, 0.01, False, None),
    ("datscan_putamen_asym", "Putamen asymmetry index", "Imaging & biofluids", None, 0, 2, 0.01, False, None),
    ("csf_abeta42", "CSF Aβ42", "Imaging & biofluids", "pg/mL", 0, 4000, 1, False, None),
    ("csf_ttau", "CSF total tau", "Imaging & biofluids", "pg/mL", 0, 1500, 1, False, None),
    ("csf_ptau", "CSF phospho-tau 181", "Imaging & biofluids", "pg/mL", 0, 200, 0.1, False, None),
    ("csf_asyn", "CSF α-synuclein", "Imaging & biofluids", "pg/mL", 0, 10000, 1, False, None),
]
FIELD_KEYS = [f[0] for f in FIELDS]
FEATURE_LABELS = {f[0]: f[1] for f in FIELDS} | {
    "pd_state_on": "Examined ON medication", "pd_state_off": "Examined OFF medication",
    "datscan_striatum_sbr": "DaTscan striatum SBR", "datscan_caudate_putamen_ratio": "Caudate/putamen ratio",
    "csf_ttau_abeta_ratio": "t-tau / Aβ42", "csf_ptau_abeta_ratio": "p-tau / Aβ42",
    "mri_brain_seg_vol": "MRI brain volume", "mri_brain_stem": "MRI brainstem volume", "mri_putamen_vol": "MRI putamen volume",
    "mri_caudate_vol": "MRI caudate volume", "mri_hippocampus_vol": "MRI hippocampus volume",
    "mri_ventricles_vol": "MRI ventricle volume", "COHORT_DEFINITION": "Cohort",
}


def num_or_nan(v):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        raise HTTPException(422, f"Not a number: {v!r}")


def to_feature_row(inp: dict) -> pd.DataFrame:
    """Form values -> the 42 model features (derived ratios computed, unknowns = NaN)."""
    row = {c: num_or_nan(inp.get(c)) for c in XGB_COLS}
    state = num_or_nan(inp.get("med_state"))
    row["pd_state_on"] = 1.0 if state == 1 else 0.0
    row["pd_state_off"] = 1.0 if state == 2 else 0.0
    if np.isnan(row["ledd"]):
        row["ledd"] = 0.0
    if np.isnan(row["hr_post_med"]):
        row["hr_post_med"] = 0.0
    c_, p_ = row["datscan_caudate_sbr"], row["datscan_putamen_sbr"]
    if not (np.isnan(c_) or np.isnan(p_)):
        row["datscan_striatum_sbr"] = (c_ + p_) / 2
        row["datscan_caudate_putamen_ratio"] = c_ / p_ if p_ else np.nan
    ab = row["csf_abeta42"]
    if not np.isnan(ab) and ab > 0:
        row["csf_ttau_abeta_ratio"] = row["csf_ttau"] / ab
        row["csf_ptau_abeta_ratio"] = row["csf_ptau"] / ab
    return pd.DataFrame([row])[XGB_COLS].astype(float)


def visits_frame(feature_rows: list[pd.DataFrame], months: list[float]) -> pd.DataFrame:
    """Stack one patient's visit feature rows into the raw frame the sequence models expect."""
    df = pd.concat(feature_rows, ignore_index=True)
    m = np.asarray(months, dtype=float)
    m = m - m[0]
    df["elapsed_months_bl"] = m
    df["delta_t_days"] = np.r_[0.0, np.diff(m) * 30.44]
    df["PATNO"] = 0
    df["visit_date"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(m * 30.44, unit="D")
    return df.reindex(columns=["PATNO", "visit_date", *ALL_FEATURE_COLS])


def drivers(X: pd.DataFrame, horizon="12m", top=10):
    """Exact TreeSHAP contributions of the XGBoost forecast."""
    contrib = artifacts()["xgb"][horizon].get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    items = [{"feature": c, "label": FEATURE_LABELS.get(c, c), "value": clean(X[c].iloc[0]), "impact": float(v),
              "entered": not np.isnan(X[c].iloc[0])}
             for c, v in zip(XGB_COLS, contrib[:-1]) if abs(v) > 1e-6]
    return float(contrib[-1]), sorted(items, key=lambda d: -abs(d["impact"]))[:top]


def similar(X: pd.DataFrame, k=10):
    """k nearest training PD patients on the core clinical picture, and what happened to them."""
    ref = artifacts()["ref"]
    keys = ["NP3TOT", "age_at_visit", "nhy_stage", "np2_total", "moca_total", "datscan_putamen_sbr"]
    q = X[keys].iloc[0]
    use = [c for c in keys if not np.isnan(q[c])]
    sd = ref[use].std().replace(0, 1)
    z = (ref[use] - q[use]) / sd
    # unknown reference values count as one SD away instead of dropping the patient
    dist = np.sqrt(z.fillna(1.0).pow(2).sum(axis=1))
    near = ref.assign(dist=dist).nsmallest(k, "dist")
    return {
        "k": int(len(near)),
        "rapid_rate": clean(near.prog_mcid_12m.mean()),
        "avg_rate": clean(ref.prog_mcid_12m.mean()),
        "median_change_12m": clean((near.target_np3tot_12m - near.NP3TOT).median()),
        "matched_on": [FEATURE_LABELS.get(c, c) for c in use],
        "patients": [{"np3_now": clean(r.NP3TOT), "np3_12m": clean(r.target_np3tot_12m),
                      "np3_24m": clean(r.target_np3tot_24m), "age": clean(r.age_at_visit),
                      "nhy": clean(r.nhy_stage), "rapid": clean(r.prog_mcid_12m)} for r in near.head(5).itertuples()],
    }


# ============================================================================ endpoints
@app.get("/api/summary")
def summary():
    a = artifacts()
    t = a["tab"]
    return {
        "n_test_patients": len(t),
        "n_test_visits": len(a["long"]),
        "rapid_progressors": int((t.prog_mcid_12m == 1).sum()),
        "median_np3": clean(t.NP3TOT.median()),
    }


@app.get("/api/models")
def models():
    """The routing table: which model answers which question, and how well it did."""
    df = read_csv("model_routing.csv")
    return {"routes": [{"input": i, "target": t, **r} for (i, t), r in routing().items()],
            "all": records(df) if df is not None else []}


@app.get("/api/patients")
def patients():
    a = artifacts()
    t = a["tab"]
    df = pd.DataFrame({
        "patno": t.PATNO, "age": t.age_at_visit, "male": t.is_male, "nhy": t.nhy_stage,
        "np3": t.NP3TOT, "putamen_sbr": t.datscan_putamen_sbr, "rapid": t.prog_mcid_12m,
        "visits": t.PATNO.map(a["n_visits"]), "cohort": t.COHORT_DEFINITION,
    }).sort_values("patno")
    return records(df)


@app.get("/api/patients/{patno}")
def patient(patno: int):
    a = artifacts()
    tab = a["tab"]
    if patno not in set(tab.PATNO):
        raise HTTPException(404, f"Patient {patno} is not in the held-out test cohort")
    row = tab[tab.PATNO == patno].iloc[0]
    raw = a["long"]
    raw = raw[(raw.PATNO == patno) & (raw.visit_date <= row.visit_date)].sort_values("visit_date").reset_index(drop=True)
    X = pd.DataFrame([row[XGB_COLS]]).astype(float)

    fc = forecast(X, raw)
    base, drv = drivers(X)
    visits = raw.reindex(columns=VISIT_COLS).copy()
    w = (fc["attention"] or {}).get("weights")
    visits["attention"] = w if w is not None and len(w) == len(visits) else np.nan
    profile = {k: clean(row.get(k)) for k in [
        "PATNO", "COHORT_DEFINITION", "age_at_visit", "is_male", "education_years", "nhy_stage", "NP3TOT",
        "np3_tremor", "np3_rigidity", "np3_bradykinesia", "np3_axial", "np1_total", "np2_total", "ledd",
        "pd_state_on", "moca_total", "upsit_total", "rbd_total", "gds_total", "datscan_putamen_sbr",
        "datscan_caudate_sbr", "datscan_striatum_sbr", "csf_asyn", "saa_positive", "elapsed_months_bl", "visit_date"]}
    return {
        "profile": profile, "visits": records(visits), "forecast": fc, "base_value": base, "drivers": drv,
        "actual": {"np3_12m": clean(row.get("target_np3tot_12m")), "np3_24m": clean(row.get("target_np3tot_24m")),
                   "rapid_12m": clean(row.get("prog_mcid_12m"))},
    }


@app.get("/api/benchmarks")
def benchmarks():
    b = read_csv("benchmark_results.csv")
    s = read_csv("statistical_significance_results.csv")
    if b is not None:   # keep the latest run of each model/horizon
        b = b.drop_duplicates(["model_name", "target_horizon"], keep="last")
    return {"results": records(b) if b is not None else [], "stats": records(s) if s is not None else []}


@app.get("/api/mpower")
def mpower():
    def opt(name):
        d = read_csv(name)
        return records(d) if d is not None else []
    return {
        "severity": opt("mpower_severity_results.csv"),
        "comparison": opt("ppmi_vs_mpower_severity.csv"),
        "spark": {"walking": opt("spark_scaling_walking.csv"), "voice": opt("spark_scaling_voice.csv")},
        "images": [f for f in ("mpower_severity_shap.png", "ppmi_vs_mpower_severity.png",
                               "spark_scaling_walking.png", "spark_scaling_voice.png")
                   if os.path.exists(os.path.join(REPORT, f))],
    }


@app.get("/api/predict/schema")
def predict_schema():
    groups = {}
    for key, label, group, unit, lo, hi, step, req, help_ in FIELDS:
        f = {"key": key, "label": label, "unit": unit, "min": lo, "max": hi, "step": step, "required": req}
        if help_ and help_.startswith("choice:"):
            f["choices"] = [{"label": a.split("=")[0], "value": float(a.split("=")[1])} for a in help_[7:].split(",")]
        elif help_:
            f["help"] = help_
        groups.setdefault(group, []).append(f)
    return {"groups": [{"name": k, "fields": v} for k, v in groups.items()],
            "routes": [{"input": i, "target": t, **r} for (i, t), r in routing().items()],
            "columns": ["patient_id", "visit_month", *FIELD_KEYS]}


@app.get("/api/predict/example")
def predict_example(patno: int | None = None):
    """A real held-out test patient's latest visit, to pre-fill the form."""
    t = artifacts()["tab"]
    t = t[t.COHORT_DEFINITION == PD_COHORT]
    row = t[t.PATNO == patno].iloc[0] if patno is not None and patno in set(t.PATNO) else t.sample(1).iloc[0]
    vals = {k: clean(row.get(k)) for k in FIELD_KEYS if k in row.index}
    vals["med_state"] = 1.0 if row.pd_state_on == 1 else 2.0 if row.pd_state_off == 1 else 0.0
    return {"patno": int(row.PATNO), "values": vals,
            "actual": {"np3_12m": clean(row.target_np3tot_12m), "np3_24m": clean(row.target_np3tot_24m)}}


def require_np3(inp, where=""):
    if np.isnan(num_or_nan(inp.get("NP3TOT"))):
        raise HTTPException(422, f"MDS-UPDRS III is required{where}")


@app.post("/api/predict")
def predict(inp: dict):
    require_np3(inp)
    X = to_feature_row(inp)
    fc = forecast(X, visits_frame([X], [0.0]))
    base, drv = drivers(X)
    filled = sum(1 for k in FIELD_KEYS if inp.get(k) not in (None, ""))
    return {**fc, "base_value": base, "drivers": drv, "similar": similar(X),
            "completeness": {"filled": filled, "total": len(FIELDS)}}


@app.post("/api/predict/batch")
def predict_batch(body: dict):
    """Many patients at once. Rows sharing a patient_id are one patient's visit history
    (ordered by visit_month), which lets the history-trained models take over where they win."""
    rows = body.get("rows") or []
    if not rows:
        raise HTTPException(422, "No rows received")
    if len(rows) > 5000:
        raise HTTPException(413, "At most 5000 rows per upload")

    patients_, order = {}, []
    for i, r in enumerate(rows):
        pid = str(r.get("patient_id") or "").strip() or f"row {i + 1}"
        if pid not in patients_:
            patients_[pid] = []
            order.append(pid)
        patients_[pid].append((i, r))

    results, errors = [], []
    for pid in order:
        vis = patients_[pid]
        try:
            months = [num_or_nan(r.get("visit_month")) for _, r in vis]
            if len(vis) > 1:
                if any(np.isnan(m) for m in months):
                    raise HTTPException(422, "visit_month is needed when a patient has several rows")
                vis = [v for _, v in sorted(zip(months, vis), key=lambda z: z[0])]
                months = sorted(months)
            else:
                months = [0.0]
            for i, r in vis:
                require_np3(r, f" (row {i + 1})")
            Xs = [to_feature_row(r) for _, r in vis]
            fc = forecast(Xs[-1], visits_frame(Xs, months))
            results.append({
                "patient_id": pid, "visits": len(vis), "situation": fc["situation"],
                "np3_now": fc["current"]["np3"],
                "pred_12m": fc["h12"]["pred"], "low_12m": fc["h12"]["low"], "high_12m": fc["h12"]["high"],
                "model_12m": fc["h12"]["label"],
                "pred_24m": fc["h24"]["pred"], "low_24m": fc["h24"]["low"], "high_24m": fc["h24"]["high"],
                "model_24m": fc["h24"]["label"], "band_24m": fc["h24"]["band"],
                "prob_rapid": fc["rapid"]["prob"], "model_rapid": fc["rapid"]["label"],
            })
        except HTTPException as e:
            errors.append({"patient_id": pid, "error": e.detail})
    return {"results": [{k: clean(v) for k, v in r.items()} for r in results], "errors": errors}


@app.get("/api/cohort")
def cohort():
    """Distributions of the held-out PD test cohort for the dashboard."""
    t = artifacts()["tab"]
    pd_ = t[t.COHORT_DEFINITION == PD_COHORT]

    def hist(s, edges):
        c, e = np.histogram(s.dropna(), bins=edges)
        return [{"bin": f"{int(e[i])}–{int(e[i + 1])}", "count": int(c[i])} for i in range(len(c))]

    chg = (pd_.target_np3tot_12m - pd_.NP3TOT).dropna()
    bands = pd_.NP3TOT.map(severity_band).value_counts()
    return {
        "n_all": len(t), "n_pd": len(pd_),
        "cohorts": [{"name": k, "count": int(v)} for k, v in t.COHORT_DEFINITION.value_counts().items()],
        "np3_hist": hist(pd_.NP3TOT, np.arange(0, 81, 8)),
        "age_hist": hist(pd_.age_at_visit, np.arange(30, 96, 5)),
        "nhy": [{"stage": f"Stage {int(k)}", "count": int(v)} for k, v in pd_.nhy_stage.value_counts().sort_index().items()],
        "change_hist": hist(chg.clip(-20, 20), np.arange(-20, 21, 4)),
        "severity_bands": [{"band": b, "count": int(bands.get(b, 0))} for b in ("Mild", "Moderate", "Severe")],
        "median_np3": clean(pd_.NP3TOT.median()),
        "median_change_12m": clean(chg.median()),
        "rapid_pct": clean(100 * pd_.prog_mcid_12m.mean()),
        "on_meds_pct": clean(100 * (pd_.ledd > 0).mean()),
        "median_age": clean(pd_.age_at_visit.median()),
        "male_pct": clean(100 * pd_.is_male.mean()),
    }


@app.get("/api/health")
def health():
    return {"ok": True}


app.mount("/report", StaticFiles(directory=REPORT), name="report")

if os.path.isdir(DIST):   # production: serve the built React app
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        return FileResponse(f if path and os.path.isfile(f) else os.path.join(DIST, "index.html"))
