"""
evaluate_model_routing.py
-------------------------
Which model should answer which question?

Scores every saved forecasting model on the 583 held-out test patients for each
prediction target (+12 m UPDRS III, +24 m UPDRS III, rapid worsening), under the two
input situations the app meets:

  history       full visit history up to the latest visit  (doctor portal, CSV with several visits)
  single_visit  only the latest visit                        (single-patient form, one-row CSV)

XGBoost only ever sees the latest visit, so its scores are identical in both situations;
sequence models (BiLSTM, fusion) lose their history in the single-visit case.

Output: report/model_routing.csv  -> read by api/server.py, which sends every prediction
to the model with the lowest test MAE (regression) or highest ROC-AUC (rapid worsening).

    .venv\\Scripts\\python src/evaluate_model_routing.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_fusion_models import (ALL_FEATURE_COLS, CLINICAL_COLS, DEMO_COLS, IMAGING_COLS,  # noqa: E402
                                 CrossAttentionFusionModel, EarlyFusionModel, IntermediateFusionModel,
                                 LateFusionModel)
from train_model1_xgboost import FEATURE_COLS as XGB_COLS  # noqa: E402
from train_model2_lstm import FEATURE_COLS as LSTM_COLS  # noqa: E402
from train_model2_lstm import LongitudinalBiLSTM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P, M, R = (os.path.join(ROOT, d) for d in ("data/processed", "models", "report"))

# key -> (label, constructor, checkpoint, feature columns)
SEQ_MODELS = {
    "intermediate_fusion": ("Intermediate Fusion", lambda: IntermediateFusionModel(emb_dim=32, hidden_dim=64, dropout=0.25),
                            "intermediate_fusion.pt", ALL_FEATURE_COLS),
    "early_fusion": ("Early Fusion", lambda: EarlyFusionModel(input_dim=len(ALL_FEATURE_COLS), hidden_dim=64, dropout=0.25),
                     "early_fusion.pt", ALL_FEATURE_COLS),
    "late_fusion": ("Late Gated Fusion", lambda: LateFusionModel(len(CLINICAL_COLS), len(IMAGING_COLS), len(DEMO_COLS),
                                                                 hidden_dim=48, dropout=0.25),
                    "late_fusion.pt", ALL_FEATURE_COLS),
    "cross_attention": ("Cross-Attention Transformer",
                        lambda: CrossAttentionFusionModel(len(CLINICAL_COLS), len(IMAGING_COLS), len(DEMO_COLS),
                                                          hidden_dim=64, num_heads=4, dropout=0.25),
                        "cross-attention_transformer.pt", ALL_FEATURE_COLS),
    "bilstm": ("Longitudinal BiLSTM", lambda: LongitudinalBiLSTM(input_dim=len(LSTM_COLS), hidden_dim=64, num_layers=2,
                                                                 dropout=0.25),
               "model2_bilstm.pt", LSTM_COLS),
}


def load_seq(key):
    label, ctor, ck, cols = SEQ_MODELS[key]
    m = ctor()
    sd = torch.load(os.path.join(M, ck), map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model_state_dict"] if isinstance(sd, dict) and "model_state_dict" in sd else sd)
    return m.eval()


def fit_prep(train_long, cols):
    """Training medians + scaler fitted on the training visits only (as in training)."""
    med = train_long[cols].median().fillna(0.0)
    return med, StandardScaler().fit(train_long[cols].fillna(med))


def apply_prep(long_df, cols, med, sc):
    """Same preprocessing as training: per-patient LOCF -> train medians -> train-fitted scaler."""
    df = long_df.sort_values(["PATNO", "visit_date"]).reset_index(drop=True).copy()
    df[cols] = df.groupby("PATNO")[cols].ffill().fillna(med)
    df[cols] = sc.transform(df[cols])
    return df


def scaled(long_df, train_long, cols):
    return apply_prep(long_df, cols, *fit_prep(train_long, cols))


def run_seq(model, seq_df, cols):
    """seq_df: one patient's scaled visits. Training feeds the *scaled* current NP3TOT as cur_scores."""
    x = torch.tensor(seq_df[cols].values, dtype=torch.float32).unsqueeze(0)
    n = len(seq_df)
    with torch.no_grad():
        p12, p24, lg, attn = model(x, torch.ones((1, n), dtype=torch.bool), torch.tensor([n]),
                                   torch.tensor([seq_df.NP3TOT.iloc[-1]], dtype=torch.float32))
    a = attn[0].reshape(-1).numpy() if attn is not None and attn[0].numel() == n else None
    return p12.item(), p24.item(), torch.sigmoid(lg).item(), a


def scores(y, p, kind):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    if kind == "rapid":
        return {"n": int(ok.sum()), "mae": np.nan, "rmse": np.nan, "auc": roc_auc_score(y, p)}
    return {"n": int(ok.sum()), "mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "auc": np.nan}


def main():
    tab = pd.read_parquet(os.path.join(P, "test_tabular_latest.parquet"))
    test_long = pd.read_parquet(os.path.join(P, "test_longitudinal.parquet"))
    train_long = pd.read_parquet(os.path.join(P, "train_longitudinal.parquet"))
    y = {"12m": tab.target_np3tot_12m.values, "24m": tab.target_np3tot_24m.values, "rapid": tab.prog_mcid_12m.values}

    rows = []

    # XGBoost: latest visit only, identical in both input situations
    X = tab[XGB_COLS].astype(float)
    preds = {}
    for h in ("12m", "24m"):
        r = xgb.XGBRegressor()
        r.load_model(os.path.join(M, f"model1_xgboost_{h}.json"))
        preds[h] = r.predict(X)
    c = xgb.XGBClassifier()
    c.load_model(os.path.join(M, "model1_xgboost_classifier.json"))
    preds["rapid"] = c.predict_proba(X)[:, 1]
    for inp in ("history", "single_visit"):
        for t in ("12m", "24m", "rapid"):
            rows.append({"model": "xgboost", "label": "Tabular XGBoost", "input": inp, "target": t,
                         **scores(y[t], preds[t], t)})

    for key, (label, _, _, cols) in SEQ_MODELS.items():
        print(f"  scoring {label}…")
        model = load_seq(key)
        s = scaled(test_long, train_long, cols)
        groups = {p: g for p, g in s.groupby("PATNO")}
        out = {inp: {t: [] for t in ("12m", "24m", "rapid")} for inp in ("history", "single_visit")}
        for _, row in tab.iterrows():
            g = groups[row.PATNO]
            g = g[g.visit_date <= row.visit_date]
            for inp, seq in (("history", g), ("single_visit", g.iloc[-1:])):
                p12, p24, pr, _ = run_seq(model, seq, cols)
                out[inp]["12m"].append(p12)
                out[inp]["24m"].append(p24)
                out[inp]["rapid"].append(pr)
        for inp in out:
            for t in out[inp]:
                rows.append({"model": key, "label": label, "input": inp, "target": t,
                             **scores(y[t], np.array(out[inp][t]), t)})

    df = pd.DataFrame(rows)
    df["best"] = False
    for (inp, t), g in df.groupby(["input", "target"]):
        idx = g.auc.idxmax() if t == "rapid" else g.mae.idxmin()
        df.loc[idx, "best"] = True
    df = df.round(4)
    df.to_csv(os.path.join(R, "model_routing.csv"), index=False)
    print(df[df.best][["input", "target", "label", "mae", "rmse", "auc"]].to_string(index=False))
    print(f"-> {os.path.join(R, 'model_routing.csv')}")


if __name__ == "__main__":
    main()
