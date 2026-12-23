from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.plot_rl_lambda_sweep")


def load_sweep(algo_dir: Path) -> pd.DataFrame:
    """Read all test_results.json under algo_dir/lambda_*/ into a DataFrame."""
    rows = []
    for lambda_dir in sorted(algo_dir.glob("lambda_*")):
        results_path = lambda_dir / "test_results.json"
        if not results_path.exists():
            logger.warning("Missing %s — skipping", results_path)
            continue
        with results_path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        m = data["metrics"]
        rows.append({
            "lambda":     float(data["lambda_cost"]),
            "auc_point":  m["auc_macro_ovr"]["point"],
            "auc_low":    m["auc_macro_ovr"]["ci_low"],
            "auc_high":   m["auc_macro_ovr"]["ci_high"],
            "cost_point": m["mean_cost"]["point"],
            "cost_low":   m["mean_cost"]["ci_low"],
            "cost_high":  m["mean_cost"]["ci_high"],
        })
    if not rows:
        raise FileNotFoundError(f"No test_results.json found under {algo_dir}/lambda_*/")
    df = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)
    return df


def plot_panel(ax, df: pd.DataFrame, point_col: str, low_col: str, high_col: str,
               color: str, marker: str, label: str) -> None:
    yerr = [df[point_col] - df[low_col], df[high_col] - df[point_col]]
    ax.errorbar(
        df["lambda"], df[point_col], yerr=yerr,
        fmt=f"{marker}-", color=color, label=label,
        capsize=3, markersize=7, linewidth=1.6, elinewidth=1.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()

    setup_logging()

    df_dqn = load_sweep(args.root / "runs" / "dqn")
    df_ppo = load_sweep(args.root / "runs" / "ppo")

    logger.info("DQN sweep:\n%s", df_dqn.to_string(index=False))
    logger.info("PPO sweep:\n%s", df_ppo.to_string(index=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=120)

    # Panel (a): AUC vs lambda
    ax = axes[0]
    plot_panel(ax, df_dqn, "auc_point", "auc_low", "auc_high",
               color="#3366cc", marker="o", label="DQN")
    plot_panel(ax, df_ppo, "auc_point", "auc_low", "auc_high",
               color="#8833cc", marker="s", label="MaskablePPO")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$ (peso del coste)")
    ax.set_ylabel("AUC macro one-vs-rest")
    ax.set_title("(a) AUC sobre el conjunto de test")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_ylim(0.4, 1.0)

    # Panel (b): mean cost vs lambda
    ax = axes[1]
    plot_panel(ax, df_dqn, "cost_point", "cost_low", "cost_high",
               color="#3366cc", marker="o", label="DQN")
    plot_panel(ax, df_ppo, "cost_point", "cost_low", "cost_high",
               color="#8833cc", marker="s", label="MaskablePPO")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda$ (peso del coste)")
    ax.set_ylabel("Coste medio por episodio")
    ax.set_title("(b) Coste medio de adquisición")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    fig.suptitle(
        "Variación del rendimiento de los agentes adaptativos con el peso del coste $\\lambda$",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = args.output_dir / "rl_lambda_sweep.png"
    out_pdf = args.output_dir / "rl_lambda_sweep.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    logger.info("Wrote %s and %s", out_png, out_pdf)
    print(f"\nWrote {out_png}\nWrote {out_pdf}")


if __name__ == "__main__":
    main()