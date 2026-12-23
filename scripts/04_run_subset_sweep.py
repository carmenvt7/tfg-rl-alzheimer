from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from tfg_alz.baselines import pareto_frontier, run_subset_sweep, to_dataframe
from tfg_alz.data import load_feature_config
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.subset_sweep")


def make_pareto_figure(
    df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    out_png: Path,
    out_pdf: Path,
    metric: str = "auc_macro",
) -> None:
    """Cost vs. AUC scatter, with Pareto frontier as a step line."""
    point_col = f"{metric}_point"
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=120)

    # All static subsets
    yerr = [
        df[point_col] - df[low_col],
        df[high_col] - df[point_col],
    ]
    ax.errorbar(
        df["cost"], df[point_col],
        yerr=yerr, fmt="o", alpha=0.45, capsize=2,
        color="#888888", ecolor="#cccccc", markersize=4.5,
        label=f"Static modality subsets (n={len(df)})",
    )

    # Pareto frontier
    front_sorted = frontier_df.sort_values("cost")
    ax.plot(
        front_sorted["cost"], front_sorted[point_col],
        marker="s", color="#cc3333", linewidth=2, markersize=8,
        label=f"Pareto frontier (n={len(front_sorted)})",
        zorder=5,
    )
    # Annotate frontier points with subset label
    for _, row in front_sorted.iterrows():
        ax.annotate(
            row["subset"],
            xy=(row["cost"], row[point_col]),
            xytext=(7, -2), textcoords="offset points",
            fontsize=8, color="#552222",
        )

    ax.set_xlabel("Total acquisition cost (relative units)")
    ax.set_ylabel(f"AUC macro (one-vs-rest, ternary)")
    ax.set_title("Static feature-subset Pareto frontier — cohort A test set")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote Pareto figure to %s and %s", out_png, out_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/subset_sweep"))
    parser.add_argument("--n-bootstrap", type=int, default=500,
                        help="Bootstrap iterations per subset (500 is enough for 64 subsets).")
    parser.add_argument("--exclude-leaky", action="store_true",
                        help="Drop CDRSB and FAQ from cognitive features (recommended for "
                             "main analysis — avoids label leakage from clinical ratings).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_logging()

    cfg = load_feature_config(args.cohort_config)
    splits_dir = args.root / cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cfg.name}_train.csv")
    test_df = pd.read_csv(splits_dir / f"{cfg.name}_test.csv")
    logger.info("Loaded train: %d | test: %d", len(train_df), len(test_df))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running subset sweep over %d modalities → 2^%d = %d subsets",
                len(cfg.modality_names), len(cfg.modality_names), 2 ** len(cfg.modality_names))
    if args.exclude_leaky:
        logger.info("EXCLUDE_LEAKY mode: dropping %s from predictor set",
                    list(cfg.all_leaky_features()))

    entries = run_subset_sweep(
        cfg, train_df, test_df,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
        exclude_leaky=args.exclude_leaky,
    )

    front = pareto_frontier(entries, metric="auc_macro")

    df = to_dataframe(entries)
    front_df = to_dataframe(front)

    out_csv = args.output_dir / "results.csv"
    df.to_csv(out_csv, index=False)
    front_csv = args.output_dir / "pareto.csv"
    front_df.to_csv(front_csv, index=False)
    logger.info("Wrote %s and %s", out_csv, front_csv)

    out_json = args.output_dir / "results.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump([
            {
                "subset": list(e.subset),
                "n_modalities": e.n_modalities,
                "cost": e.cost,
                "n_features": e.n_features,
                "metrics": e.metrics,
            }
            for e in entries
        ], fh, indent=2, default=str)
    logger.info("Wrote %s", out_json)

    make_pareto_figure(
        df, front_df,
        out_png=args.output_dir / "pareto.png",
        out_pdf=args.output_dir / "pareto.pdf",
    )

    # Print frontier table
    print("\n=== STATIC PARETO FRONTIER (AUC macro) ===")
    print(f"{'Subset':<60} {'Cost':>6} {'AUC':>10} {'CI':>20}")
    print("-" * 100)
    for _, row in front_df.sort_values("cost").iterrows():
        ci = f"[{row['auc_macro_ci_low']:.3f}, {row['auc_macro_ci_high']:.3f}]"
        print(f"{row['subset']:<60} {row['cost']:>6.1f} "
              f"{row['auc_macro_point']:>10.3f} {ci:>20}")


if __name__ == "__main__":
    main()
