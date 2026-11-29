"""mPower: turn raw recordings into one feature row per recording.

    python src/mpower_extract_features.py voice    [--workers 8] [--limit N]
    python src/mpower_extract_features.py tapping
    python src/mpower_extract_features.py walking

Reads the download manifests in D:/mpower (Parkinson's + healthy-control ones)
and writes D:/mpower/features/<modality>_features.csv. Resumable: records that
are already in the output file are skipped.

Voice   (sustained "aaah", 10 s)  -> eGeMAPSv02 (88) + MFCC-40/delta/delta2 stats (480)
                                     following Johnson & Logeswari (2026) sec. 3.1-3.2
Tapping (20 s two-button tapping)  -> speed, rhythm, fatigue, accuracy, phone shake
Walking rest (30 s standing still) -> tremor band power, sway, jerk (deviceMotion)
"""
import os

# One math thread per worker process: with N parallel workers, letting numpy/numba/
# openSMILE each start one thread per CPU oversubscribes the machine and gets slower.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import signal, stats

warnings.filterwarnings("ignore")

ROOT = r"D:\mpower"
OUT_DIR = os.path.join(ROOT, "features")
SR = 44100

MANIFESTS = {
    "voice":   ["voice_manifest.csv", "voice_controls_manifest.csv"],
    "tapping": ["tapping_manifest.csv", "tapping_controls_manifest.csv"],
    "walking": ["walking_rest_manifest.csv", "walking_rest_controls_manifest.csv"],
}


# ----------------------------------------------------------------------------- helpers
def load_records(modality):
    frames = []
    for name in MANIFESTS[modality]:
        p = os.path.join(ROOT, name)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    m = pd.concat(frames, ignore_index=True)
    m = m[m.path.notna()]
    m = m[m.path.map(os.path.exists)]
    # one row per record, one column per file type
    m = m.drop_duplicates(["recordId", "column"])
    wide = m.pivot(index="recordId", columns="column", values="path")
    wide.columns.name = None
    meta = m.drop_duplicates("recordId").set_index("recordId")[["healthCode", "createdOn", "medTimepoint", "dx"]]
    return meta.join(wide).reset_index()


def safe_stats(x, prefix):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {f"{prefix}_{k}": np.nan for k in ("mean", "std", "median", "iqr", "cv")}
    mean = x.mean()
    return {f"{prefix}_mean": mean, f"{prefix}_std": x.std(), f"{prefix}_median": np.median(x),
            f"{prefix}_iqr": stats.iqr(x), f"{prefix}_cv": x.std() / mean if mean else np.nan}


def motion_features(t, sig, prefix):
    """Tremor / sway features of a 1-D motion signal sampled at irregular times t (s)."""
    out = {}
    if len(sig) < 200:
        return out
    fs = 1.0 / np.median(np.diff(t))
    sig = sig - np.mean(sig)
    out[f"{prefix}_rms"] = np.sqrt(np.mean(sig ** 2))
    out[f"{prefix}_iqr"] = stats.iqr(sig)
    out[f"{prefix}_range"] = np.ptp(sig)
    out[f"{prefix}_jerk_rms"] = np.sqrt(np.mean((np.diff(sig) * fs) ** 2))
    f, pxx = signal.welch(sig, fs=fs, nperseg=min(len(sig), 512))
    band = lambda lo, hi: pxx[(f >= lo) & (f < hi)].sum()
    total = band(0.5, 15) or np.nan
    out[f"{prefix}_tremor_power"] = band(3.5, 7.5)
    out[f"{prefix}_tremor_ratio"] = band(3.5, 7.5) / total
    out[f"{prefix}_low_ratio"] = band(0.5, 3.5) / total
    sel = (f >= 0.5) & (f < 15)
    out[f"{prefix}_dom_freq"] = f[sel][np.argmax(pxx[sel])] if sel.any() else np.nan
    p = pxx[sel] / pxx[sel].sum() if sel.any() and pxx[sel].sum() > 0 else None
    out[f"{prefix}_spec_entropy"] = -(p * np.log2(p + 1e-12)).sum() if p is not None else np.nan
    return out


# ----------------------------------------------------------------------------- voice
_SMILE = None


def voice_features(row):
    global _SMILE
    import imageio_ffmpeg
    import librosa
    import opensmile
    if _SMILE is None:
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    path = row["audio_audio.m4a"]
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", path,
                          "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, timeout=60).stdout
    y = np.frombuffer(raw, np.float32).astype(np.float64)
    out = {"duration_raw": len(y) / SR}
    # 1) trim leading/trailing silence, 2) 80-8000 Hz band-pass, 3) per-recording z-score
    y, _ = librosa.effects.trim(y, top_db=30)
    out["duration_voiced"] = len(y) / SR
    if len(y) < SR:                      # less than 1 s of voice -> unusable
        out["usable"] = 0
        return out
    sos = signal.butter(4, [80, 8000], btype="bandpass", fs=SR, output="sos")
    y = signal.sosfiltfilt(sos, y)
    y = (y - y.mean()) / (y.std() + 1e-9)
    out["usable"] = 1
    eg = _SMILE.process_signal(y.astype(np.float32), SR).iloc[0]
    out.update({f"eg_{k}": v for k, v in eg.items()})
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    width = min(9, mf.shape[1] - (1 - mf.shape[1] % 2))
    d1 = librosa.feature.delta(mf, width=width)
    d2 = librosa.feature.delta(mf, order=2, width=width)
    for name, mat in (("mfcc", mf), ("dmfcc", d1), ("ddmfcc", d2)):
        for i in range(mat.shape[0]):
            c = mat[i]
            out[f"{name}{i+1}_mean"] = c.mean()
            out[f"{name}{i+1}_std"] = c.std()
            out[f"{name}{i+1}_skew"] = stats.skew(c)
            out[f"{name}{i+1}_kurt"] = stats.kurtosis(c)
    return out


# ----------------------------------------------------------------------------- tapping
_COORD = re.compile(r"\{\s*([-\d.eE]+)\s*,\s*([-\d.eE]+)\s*\}")


def tapping_features(row):
    out = {}
    p = row.get("tapping_results.json.TappingSamples")
    if isinstance(p, str):
        taps = pd.DataFrame(json.load(open(p)))
        if len(taps):
            xy = taps.TapCoordinate.str.extract(_COORD).astype(float)
            taps["x"], taps["y"] = xy[0], xy[1]
            hit = taps[taps.TappedButtonId != "TappedButtonNone"].reset_index(drop=True)
            out["tap_n_total"] = len(taps)
            out["tap_n_hits"] = len(hit)
            out["tap_miss_frac"] = 1 - len(hit) / len(taps)
            if len(hit) >= 4:
                t = hit.TapTimeStamp.to_numpy()
                dur = t[-1] - t[0]
                out["tap_duration"] = dur
                out["tap_rate"] = (len(hit) - 1) / dur if dur > 0 else np.nan
                iti = np.diff(t)
                out.update(safe_stats(iti, "tap_iti"))
                out["tap_iti_min"] = iti.min()
                out["tap_alternation"] = (hit.TappedButtonId.values[1:] != hit.TappedButtonId.values[:-1]).mean()
                # fatigue: does the rhythm slow down over the 20 s?
                out["tap_iti_slope"] = stats.linregress(np.arange(len(iti)), iti).slope if len(iti) > 2 else np.nan
                half = len(iti) // 2
                out["tap_fatigue_ratio"] = iti[half:].mean() / iti[:half].mean() if half else np.nan
                # accuracy: how scattered are taps around each button's centre
                disp = []
                for _, g in hit.groupby("TappedButtonId"):
                    if len(g) >= 3:
                        disp.append(np.hypot(g.x - g.x.mean(), g.y - g.y.mean()))
                if disp:
                    out.update(safe_stats(np.concatenate(disp), "tap_drift"))
    p = row.get("accel_tapping.json.items")
    if isinstance(p, str):
        a = pd.DataFrame(json.load(open(p)))
        if len(a) > 200:
            mag = np.sqrt(a.x ** 2 + a.y ** 2 + a.z ** 2).to_numpy()
            out.update(motion_features(a.timestamp.to_numpy(), mag, "tapacc"))
    return out


# ----------------------------------------------------------------------------- walking (rest)
def walking_features(row):
    out = {}
    p = row.get("deviceMotion_walking_rest.json.items")
    if isinstance(p, str):
        d = pd.json_normalize(json.load(open(p)))
        if len(d) > 300:
            t = d.timestamp.to_numpy()
            keep = (t - t[0]) > 1.0                       # drop first second (phone settling)
            d, t = d[keep], t[keep]
            ua = d[["userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]].to_numpy()
            rr = d[["rotationRate.x", "rotationRate.y", "rotationRate.z"]].to_numpy()
            gr = d[["gravity.x", "gravity.y", "gravity.z"]].to_numpy()
            out["rest_duration"] = t[-1] - t[0]
            out.update(motion_features(t, np.linalg.norm(ua, axis=1), "rest_acc"))
            out.update(motion_features(t, np.linalg.norm(rr, axis=1), "rest_rot"))
            for i, ax in enumerate("xyz"):
                out.update(motion_features(t, ua[:, i], f"rest_acc{ax}"))
            # postural sway: how much the phone's tilt wanders
            out["rest_sway_x_std"] = gr[:, 0].std()
            out["rest_sway_y_std"] = gr[:, 1].std()
            out["rest_sway_area"] = np.pi * gr[:, 0].std() * gr[:, 1].std()
    return out


FUNCS = {"voice": voice_features, "tapping": tapping_features, "walking": walking_features}


def run_one(modality, row):
    try:
        feats = FUNCS[modality](row)
        feats["error"] = ""
    except Exception as e:                                   # keep going on bad files
        feats = {"error": f"{type(e).__name__}: {e}"[:200]}
    return {"recordId": row["recordId"], **feats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modality", choices=FUNCS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{a.modality}_features.csv")
    recs = load_records(a.modality)
    done = set(pd.read_csv(out_path, usecols=["recordId"]).recordId) if os.path.exists(out_path) else set()
    todo = recs[~recs.recordId.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"[{a.modality}] {len(recs)} records, {len(done)} done, {len(todo)} to process", flush=True)

    meta = recs.set_index("recordId")[["healthCode", "createdOn", "medTimepoint", "dx"]]
    buf, n, t0 = [], 0, time.time()

    def flush():
        nonlocal buf
        if not buf:
            return
        df = meta.join(pd.DataFrame(buf).set_index("recordId"), how="inner").reset_index()
        if os.path.exists(out_path):                         # keep column order stable
            cols = pd.read_csv(out_path, nrows=0).columns
            df = df.reindex(columns=cols.union(df.columns, sort=False))
            old = pd.read_csv(out_path)
            if list(df.columns) != list(old.columns):
                pd.concat([old, df], ignore_index=True).to_csv(out_path, index=False)
                buf = []
                return
        df.to_csv(out_path, mode="a", index=False, header=not os.path.exists(out_path))
        buf = []

    rows = todo.to_dict("records")
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_one, a.modality, r) for r in rows]
        for f in as_completed(futs):
            buf.append(f.result())
            n += 1
            if n % 500 == 0 or n == len(rows):
                flush()
                rate = n / (time.time() - t0)
                print(f"[{a.modality}] {n}/{len(rows)} | {rate:.1f} rec/s | "
                      f"ETA {(len(rows)-n)/rate/60:.0f} min", flush=True)
    flush()
    print(f"[{a.modality}] done -> {out_path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
