from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from experiments.predictive_performance import setup_logging, run_with_runtime
from experiments.exp_utils import load_openml_for_task, append_csv, completed_datasets

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--out-folds-csv", type=str, required=True)

    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noninferiority-delta", type=float, default=0.0)
    ap.add_argument("--verbose", type=int, default=1)
    ap.add_argument("--out-runtime-csv", type=str, default="", help="Optional: per-model runtime CSV (fit/predict).")
    ap.add_argument("--resume", action="store_true", help="Skip datasets already in out-folds-csv")
    args = ap.parse_args()

    setup_logging(args.verbose)

    manifest = pd.read_csv(args.manifest)
    out_folds = Path(args.out_folds_csv)

    done = completed_datasets(out_folds) if args.resume else set()
    out_runtime = Path(args.out_runtime_csv) if args.out_runtime_csv else None
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="OpenML predictive performance"):
        task_id = int(row["task_id"])

        # Load X,y on demand (no cache on disk)
        X, y, task_kind, dataset_name = load_openml_for_task(task_id)

        if dataset_name in done:
            continue

        folds_df, runtime_df = run_with_runtime(
            X=X,
            y=y,
            dataset_name=dataset_name,
            task=task_kind,
            seed=args.seed,
            outer_folds=args.outer_folds,
            inner_folds=args.inner_folds,
            n_jobs=args.n_jobs,
            noninferiority_delta=args.noninferiority_delta,
            verbose=args.verbose,
        )


        for df in (folds_df, runtime_df):
            df["openml_task_id"] = task_id
            df["openml_dataset_id"] = int(row["dataset_id"])

        append_csv(folds_df, out_folds)
        if out_runtime is not None:
            append_csv(runtime_df, out_runtime)


if __name__ == "__main__":
    main()