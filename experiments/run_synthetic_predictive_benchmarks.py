from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from experiments.predictive_performance import setup_logging, run, run_with_runtime
from experiments.exp_utils import append_csv, completed_datasets


def load_synthetic_dataset(csv_path: Path):
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c.startswith("x")]
    feature_cols = sorted(feature_cols, key=lambda s: int(s[1:]))

    X = df[feature_cols]
    y = df["target"]

    # infer task from metadata filename
    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    task = meta["task"]

    return X, y, task, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-dir", type=str, required=True)
    ap.add_argument("--out-folds-csv", type=str, required=True)

    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noninferiority-delta", type=float, default=0.0)
    ap.add_argument("--verbose", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-runtime-csv", type=str, default="", help="Optional: per-model runtime CSV (fit/predict).")

    args = ap.parse_args()
    setup_logging(args.verbose)

    synthetic_dir = Path(args.synthetic_dir)
    out_folds = Path(args.out_folds_csv)

    done = completed_datasets(out_folds) if args.resume else set()

    csv_files = sorted(synthetic_dir.glob("synthetic_*.csv"))

    for csv_path in tqdm(csv_files, desc="Synthetic predictive performance"):

        dataset_name = csv_path.stem

        if dataset_name in done:
            continue

        X, y, task, meta = load_synthetic_dataset(csv_path)

        out_runtime = Path(args.out_runtime_csv) if args.out_runtime_csv else None

        if out_runtime is None:
            folds_df, _ = run(
                X=X, y=y, dataset_name=dataset_name, task=task,
                seed=args.seed, outer_folds=args.outer_folds, inner_folds=args.inner_folds,
                n_jobs=args.n_jobs, noninferiority_delta=args.noninferiority_delta, verbose=args.verbose,
            )
            runtime_df = None
        else:
            folds_df, runtime_df = run_with_runtime(
                X=X, y=y, dataset_name=dataset_name, task=task,
                seed=args.seed, outer_folds=args.outer_folds, inner_folds=args.inner_folds,
                n_jobs=args.n_jobs, noninferiority_delta=args.noninferiority_delta, verbose=args.verbose,
            )

        for df in (folds_df, runtime_df):
            df["p_total"] = meta["p_total"]
            df["p_informative"] = meta["p_informative"]
            df["p_dummy"] = meta["p_dummy"]

        append_csv(folds_df, out_folds)
        append_csv(runtime_df, out_runtime)


if __name__ == "__main__":
    main()