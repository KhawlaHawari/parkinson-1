"""PPMI vs mPower: same severity target, same models, same evaluation.

    python src/ppmi_vs_mpower_severity.py      (run mpower_train_severity.py first)

Task on both datasets: predict a person's CURRENT self-reported MDS-UPDRS Part II score
(motor experiences of daily living) - one row per person with Parkinson's.
  * mPower : 10 of the 13 Part II items, 0-40   (from report/mpower_severity_results.csv)
  * PPMI   : all 13 items (np2_total), 0-52, latest visit that has it

What each dataset can use as input:
  * mPower : smartphone sensors (voice, tapping, walking-at-rest) + demographics
  * PPMI   : clinician motor exam (MDS-UPDRS Part III), non-motor scales, biomarkers,
             imaging + demographics
Daily-function questionnaires that overlap with the target (Part I, Part IV, Schwab &
England) are NOT used as inputs, so neither dataset gets a near-copy of its target.

Fairness:
  * same models + 5x5-fold CV as mpower_train_severity.py (imported, not copied)
  * MAE reported both in points and as % of the scale maximum (40 vs 52)
  * PPMI is also re-run on random subsets of 314 patients = the mPower fusion sample
    size, so differences are not just "PPMI has 6x more people"

Outputs: report/ppmi_vs_mpower_severity.csv, report/ppmi_vs_mpower_severity.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mpower_train_severity as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPMI = os.path.join(ROOT, "data", "processed", "multimodal_longitudinal.parquet")
REPORT = os.path.join(ROOT, "report")
MPOWER_N = 314

DEMO = ["age", "male", "years_in_study", "on_meds"]
MOTOR = ["NP3TOT", "np3_tremor", "np3_rigidity", "np3_bradykinesia", "np3_axial",
         "nhy_stage", "dyskinesia_present", "pd_state_on", "hr_post_med"]
NONMOTOR_BIO = ["moca_total", "scopa_aut_total", "gds_total", "ess_total", "rbd_total",
                "upsit_total", "saa_positive", "csf_abeta42", "csf_ttau", "csf_ptau", "csf_asyn",
                "datscan_caudate_sbr", "datscan_putamen_sbr", "datscan_striatum_sbr",
                "datscan_putamen_asym", "mri_etiv", "mri_putamen_vol", "mri_caudate_vol",
                "mri_hippocampus_vol", "mri_ventricles_vol", "education_years"]


def load_ppmi():
    m = pd.read_parquet(PPMI)
    m = m[m.COHORT_DEFINITION.eq("Parkinson's Disease") & m.np2_total.notna()]
    last = m.sort_values("visit_seq").groupby("PATNO").tail(1).set_index("PATNO")
    df = pd.DataFrame(index=last.index)
    df["age"] = last.age_at_visit
    df["male"] = last.is_male.astype(float)
    df["years_in_study"] = last.elapsed_months_bl / 12      # PPMI enrols within ~2 y of diagnosis
    df["on_meds"] = (last.ledd.fillna(0) > 0).astype(float)
    for c in MOTOR + NONMOTOR_BIO:
        df[c] = pd.to_numeric(last[c], errors="coerce")
    df["np2_total"] = last.np2_total
    return df


def run(name, X, y, rows, subsample=None):
    """Same 5x5 CV as mPower; optional random subset of `subsample` people per repeat."""
    for mname, model in [("Mean baseline", None)] + list(mp.models().items()):
        runs = []
        for s in mp.SEEDS:
            if subsample:
                idx = np.random.RandomState(s).choice(len(y), subsample, replace=False)
                Xs, ys = X.iloc[idx], y[idx]
            else:
                Xs, ys = X, y
            runs.append(mp.metrics(ys, mp.cv_predict(model, Xs, ys, s)))
        r = pd.DataFrame(runs)
        row = {"dataset": "PPMI", "feature_set": name, "model": mname,
               "n_people": subsample or len(y), "scale_max": 52}
        for k in r:
            row[k], row[k + "_sd"] = r[k].mean(), r[k].std()
        rows.append(row)
        print(f"   {mname:14s} MAE {row['MAE']:.2f}  R2 {row['R2']:+.3f}  r {row['Pearson_r']:.3f}", flush=True)


def main():
    df = load_ppmi()
    y = df.np2_total.to_numpy()
    print(f"PPMI patients with Parkinson's + Part II: {len(df)} "
          f"(mean {y.mean():.1f}, sd {y.std():.1f}, range {y.min():.0f}-{y.max():.0f})")
    sets = {
        "Demographics only": DEMO,
        "Motor exam (Part III) only": MOTOR,
        "Motor exam + demographics": MOTOR + DEMO,
        "Non-motor + biomarkers + demographics": NONMOTOR_BIO + DEMO,
        "All clinical (motor + non-motor + biomarkers + demo)": MOTOR + NONMOTOR_BIO + DEMO,
    }
    rows = []
    for name, cols in sets.items():
        print(f"\n== PPMI {name}: {len(df)} people, {len(cols)} features", flush=True)
        run(name, df[cols], y, rows)
    for name in ("Demographics only", "Motor exam + demographics",
                 "All clinical (motor + non-motor + biomarkers + demo)"):
        print(f"\n== PPMI {name} @ n={MPOWER_N}", flush=True)
        run(f"{name} [n={MPOWER_N} subsets]", df[sets[name]], y, rows, subsample=MPOWER_N)

    ppmi = pd.DataFrame(rows)
    mpw = pd.read_csv(os.path.join(REPORT, "mpower_severity_results.csv")).assign(dataset="mPower", scale_max=40)
    allr = pd.concat([mpw, ppmi], ignore_index=True)
    allr["MAE_pct_of_scale"] = 100 * allr.MAE / allr.scale_max
    cols = ["dataset", "feature_set", "model", "n_people", "MAE", "MAE_pct_of_scale", "RMSE",
            "R2", "R2_sd", "Pearson_r", "Spearman_rho"]
    allr[cols].round(4).to_csv(os.path.join(REPORT, "ppmi_vs_mpower_severity.csv"), index=False)

    best = allr.loc[allr.groupby(["dataset", "feature_set"]).R2.idxmax()]
    best = best[~best.feature_set.str.contains(r"people\)")].sort_values(["dataset", "R2"])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(best) + 1.5))
    colors = best.dataset.map({"mPower": "#DD8452", "PPMI": "#4C72B0"})
    ax.barh(best.dataset + ": " + best.feature_set + "  [" + best.model + "]",
            best.R2, xerr=best.R2_sd, color=colors)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("R² for current MDS-UPDRS Part II (5×5-fold CV, unseen people)")
    ax.set_title("Severity prediction: mPower smartphone (orange) vs PPMI clinic (blue)")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "ppmi_vs_mpower_severity.png"), dpi=150)

    print("\nBest model per feature set:")
    print(best[["dataset", "feature_set", "model", "n_people", "MAE", "MAE_pct_of_scale", "R2",
                "Pearson_r"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
