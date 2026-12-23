from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from tfg_alz.data import load_feature_config, make_subject_splits
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.make_splits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--splits-config", type=Path, default=Path("configs/splits.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    setup_logging()

    cohort_cfg = load_feature_config(args.cohort_config)
    with args.splits_config.open("r", encoding="utf-8") as fh:
        splits_cfg = yaml.safe_load(fh)["splits"]

    processed_dir = args.root / cohort_cfg.paths["processed_dir"]
    splits_dir = args.root / cohort_cfg.paths["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)

    cohort_csv = processed_dir / f"{cohort_cfg.name}.csv"
    if not cohort_csv.exists():
        raise FileNotFoundError(
            f"Processed cohort not found at {cohort_csv}. "
            f"Run scripts/01_build_dataset.py first."
        )

    df = pd.read_csv(cohort_csv)
    logger.info("Loaded cohort %s: %d visits × %d cols", cohort_cfg.name, len(df), df.shape[1])

    assignment = make_subject_splits(
        df,
        train_frac=float(splits_cfg["train_frac"]),
        val_frac=float(splits_cfg["val_frac"]),
        test_frac=float(splits_cfg["test_frac"]),
        stratify_by=str(splits_cfg["stratify_by"]),
        group_column=str(splits_cfg["group_column"]),
        seed=int(splits_cfg["seed"]),
    )

    # Write per-split CSVs
    for name, split_df in (("train", assignment.train),
                           ("val", assignment.val),
                           ("test", assignment.test)):
        out = splits_dir / f"{cohort_cfg.name}_{name}.csv"
        split_df.to_csv(out, index=False)
        logger.info("Wrote %s split: %s (%d visits, %d subjects)",
                    name, out, len(split_df), split_df["RID"].nunique())

    # Write the RID → split mapping so downstream code can reconstruct without re-running
    assignments_out = splits_dir / f"{cohort_cfg.name}_assignments.json"
    with assignments_out.open("w", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in assignment.rid_to_split.items()}, fh, indent=2)
    logger.info("Wrote RID assignments to %s", assignments_out)

    # Write the human-readable summary
    summary_out = splits_dir / f"{cohort_cfg.name}_summary.json"
    with summary_out.open("w", encoding="utf-8") as fh:
        json.dump(assignment.summary(), fh, indent=2, default=str)
    logger.info("Wrote split summary to %s", summary_out)

    # Print a clean table to stdout for the user
    print("\n=== SPLIT SUMMARY ===")
    print(json.dumps(assignment.summary(), indent=2, default=str))


if __name__ == "__main__":
    main()
