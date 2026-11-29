"""mPower feature extraction on Apache Spark (the project's "Big Data" pipeline).

Same feature code as mpower_extract_features.py (imported, not copied), but the
records are distributed over Spark executors instead of a Python process pool.

    # full run, all cores -> D:/mpower/features_spark/<modality>_features.parquet
    python src/mpower_spark_features.py run walking
    python src/mpower_spark_features.py run tapping
    python src/mpower_spark_features.py run voice

    # scaling benchmark for the report (same sample, 1/2/4/8 cores)
    python src/mpower_spark_features.py benchmark walking --sample 2000
    -> report/spark_scaling_<modality>.csv and .png

Runs Spark in local mode with the portable JDK in D:/tools/jdk (no Hadoop/winutils
needed: results are collected to the driver and written with pyarrow).
"""
import os

# one math thread per Spark Python worker (inherited by the workers) - see mpower_extract_features
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), "report")
OUT_DIR = r"D:\mpower\features_spark"

jdks = sorted(glob.glob(r"D:\tools\jdk\jdk-*"))
if jdks and not os.environ.get("JAVA_HOME"):
    os.environ["JAVA_HOME"] = jdks[-1]
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
# local mode: Python workers are child processes of this PC, so they can import the
# feature module straight from src/ (addPyFile would need Hadoop's winutils on Windows)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, HERE)

import pandas as pd                                    # noqa: E402
from pyspark.sql import SparkSession                    # noqa: E402

import mpower_extract_features as fx                    # noqa: E402


def make_spark(cores):
    return (SparkSession.builder.master(f"local[{cores}]")
            .appName(f"mpower-features-{cores}c")
            .config("spark.driver.memory", "4g")
            .config("spark.python.worker.reuse", "true")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def extract(spark, modality, recs, partitions):
    """Distribute records over Spark and run the per-record feature function."""
    rows =recs.where(pd.notna(recs), None).to_dict("records")

    def per_partition(it):
        import mpower_extract_features as f            # imported on the executor
        for r in it:
            yield f.run_one(modality, r)

    out = spark.sparkContext.parallelize(rows, partitions).mapPartitions(per_partition).collect()
    meta = recs.set_index("recordId")[["healthCode", "createdOn", "medTimepoint", "dx"]]
    return meta.join(pd.DataFrame(out).set_index("recordId"), how="inner").reset_index()


def cmd_run(a):
    recs = fx.load_records(a.modality)
    cores = a.cores or os.cpu_count()
    spark = make_spark(cores)
    t0 = time.time()
    df = extract(spark, a.modality, recs, cores * 4)
    dt = time.time() - t0
    spark.stop()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{a.modality}_features.parquet")
    df.to_parquet(path, index=False)
    print(f"[{a.modality}] {len(df)} records in {dt/60:.1f} min on {cores} cores "
          f"({len(df)/dt:.1f} rec/s) -> {path}")


def cmd_benchmark(a):
    recs = fx.load_records(a.modality).sample(n=a.sample, random_state=0)
    rows = []
    for cores in a.cores_list:
        spark = make_spark(cores)
        extract(spark, a.modality, recs.head(cores * 2), cores)      # warm-up (JIT, imports)
        t0 = time.time()
        df = extract(spark, a.modality, recs, cores * 4)
        dt = time.time() - t0
        spark.stop()
        rows.append({"modality": a.modality, "cores": cores, "records": len(df),
                     "seconds": round(dt, 1), "records_per_sec": round(len(df) / dt, 2)})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res["speedup"] = (res.seconds.iloc[0] / res.seconds).round(2)
    res["efficiency"] = (res.speedup / (res.cores / res.cores.iloc[0])).round(2)
    os.makedirs(REPORT, exist_ok=True)
    stem = os.path.join(REPORT, f"spark_scaling_{a.modality}")
    res.to_csv(stem + ".csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(res.cores, res.speedup, "o-", label="measured")
    ax.plot(res.cores, res.cores / res.cores.iloc[0], "--", color="grey", label="ideal (linear)")
    ax.set_xlabel("Spark cores (local mode)")
    ax.set_ylabel("speed-up vs. 1 core")
    ax.set_title(f"mPower {a.modality} feature extraction\n{a.sample} recordings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(stem + ".png", dpi=150)
    print(res.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("modality", choices=fx.FUNCS)
    r.add_argument("--cores", type=int, default=0)
    b = sub.add_parser("benchmark")
    b.add_argument("modality", choices=fx.FUNCS)
    b.add_argument("--sample", type=int, default=2000)
    b.add_argument("--cores-list", type=int, nargs="+", default=[1, 2, 4, 8])
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_benchmark(a)


if __name__ == "__main__":
    main()
