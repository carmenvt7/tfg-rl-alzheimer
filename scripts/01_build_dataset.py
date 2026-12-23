from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from tfg_alz.data import build_cohort_a, load_feature_config, load_raw_tadpole
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.build_dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cohort.yaml"),
        help="Path to cohort YAML config.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root (paths in YAML are interpreted relative to this).",
    )
    args = parser.parse_args()

    setup_logging()

    cfg = load_feature_config(args.config)
    logger.info("Cohort: %s — %s", cfg.name, cfg.description)
    logger.info("Modalities (%d): %s", len(cfg.modalities), cfg.modality_names)
    logger.info("Cost vector: %s", cfg.cost_vector)

    raw_csv = args.root / cfg.paths["raw_csv"]
    raw = load_raw_tadpole(raw_csv)

    cohort = build_cohort_a(raw, cfg)

    processed_dir = args.root / cfg.paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    out_csv = processed_dir / f"{cfg.name}.csv"
    cohort.to_csv(out_csv, index=False)
    logger.info("Wrote processed cohort to %s (%d rows × %d cols)",
                out_csv, len(cohort), cohort.shape[1])

    # Summary JSON for quick inspection and for inclusion in the memoria
    summary = {
        "cohort_name": cfg.name,
        "n_visits": int(len(cohort)),
        "n_subjects": int(cohort["RID"].nunique()),
        "class_balance_dx3": cohort["DX3"].value_counts().to_dict(),
        "class_balance_dx_bl3": cohort["DX_bl3"].value_counts().to_dict(),
        "modalities": [m.name for m in cfg.modalities],
        "n_features_per_modality": {m.name: len(m.features) for m in cfg.modalities},
        "n_demographic_features": len(cfg.demographics),
        "total_acquirable_features": sum(len(m.features) for m in cfg.modalities),
        "feature_value_stats": {
            col: {
                "mean": float(cohort[col].mean()),
                "std": float(cohort[col].std()),
                "min": float(cohort[col].min()),
                "max": float(cohort[col].max()),
            }
            for col in cohort.columns
            if pd.api.types.is_numeric_dtype(cohort[col]) and col not in ("RID", "DX3_int")
        },
    }
    out_json = processed_dir / f"{cfg.name}_summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    logger.info("Wrote summary to %s", out_json)


if __name__ == "__main__":
    main()
