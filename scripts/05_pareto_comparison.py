from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.pareto_comparison")


SUBSET_ABBR = {
    "(demographics_only)": "Demos",
    "cognitive": "Cog",
    "cognitive+apoe": "Cog+A",
    "cognitive+mri": "Cog+M",
    "cognitive+apoe+mri": "Cog+A+M",
    "cognitive+csf": "Cog+S",
    "cognitive+fdg_pet": "Cog+F",
    "cognitive+amyloid_pet": "Cog+Y",
    "cognitive+mri+csf": "Cog+M+S",
    "cognitive+mri+fdg_pet": "Cog+M+F",
    "cognitive+mri+amyloid_pet": "Cog+M+Y",
    "cognitive+mri+fdg_pet+csf": "Cog+M+F+S",
    "cognitive+mri+fdg_pet+amyloid_pet": "Cog+M+F+Y",
    "cognitive+apoe+mri+fdg_pet+amyloid_pet+csf": "Panel",
}


def _scatter_panel(ax, df: pd.DataFrame, front_df: pd.DataFrame, title: str) -> None:
    point = "auc_macro_point"
    lo = "auc_macro_ci_low"
    hi = "auc_macro_ci_high"

    yerr = [df[point] - df[lo], df[hi] - df[point]]
    ax.errorbar(
        df["cost"], df[point], yerr=yerr,
        fmt="o", alpha=0.45, capsize=2,
        color="#888888", ecolor="#cccccc", markersize=4.5,
        label=f"Static subsets (n={len(df)})",
    )
    front_sorted = front_df.sort_values("cost").reset_index(drop=True)
    ax.plot(
        front_sorted["cost"], front_sorted[point],
        marker="s", color="#cc3333", linewidth=2, markersize=8,
        label=f"Pareto frontier (n={len(front_sorted)})",
        zorder=5,
    )

    # Alternate label position above/below to avoid overlap
    for i, (_, row) in enumerate(front_sorted.iterrows()):
        label = SUBSET_ABBR.get(row["subset"], row["subset"])
        if i % 2 == 0:
            xytext = (6, -14)
            va = "top"
        else:
            xytext = (6, 10)
            va = "bottom"
        ax.annotate(
            label,
            xy=(row["cost"], row[point]),
            xytext=xytext, textcoords="offset points",
            fontsize=8, color="#552222",
            va=va,
        )

    ax.set_xlabel("Total acquisition cost (relative units)")
    ax.set_ylabel("AUC macro (one-vs-rest, ternary)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlim(-5, 140)  # extra room on the right for the panel label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()

    setup_logging()

    base_full = args.root / "runs" / "subset_sweep"
    base_clean = args.root / "runs" / "subset_sweep_clean"

    df_full = pd.read_csv(base_full / "results.csv")
    df_clean = pd.read_csv(base_clean / "results.csv")
    front_full = pd.read_csv(base_full / "pareto.csv")
    front_clean = pd.read_csv(base_clean / "pareto.csv")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=120)

    _scatter_panel(
        axes[0], df_full, front_full,
        title="(a) Full predictor set — includes CDRSB and FAQ\n(label-leaking clinical ratings)",
    )
    _scatter_panel(
        axes[1], df_clean, front_clean,
        title="(b) Clean predictor set — CDRSB and FAQ dropped\n(main analysis)",
    )

    fig.suptitle(
        "Static feature-subset Pareto frontier: impact of label-leaking clinical ratings",
        fontsize=12,
    )
    fig.tight_layout()

    out_png = args.output_dir / "pareto_comparison.png"
    out_pdf = args.output_dir / "pareto_comparison.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s and %s", out_png, out_pdf)


if __name__ == "__main__":
    main()
