from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.pareto_sweep")


DEFAULT_LAMBDAS = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]


def lambda_tag(lambda_cost: float) -> str:
    return f"lambda_{lambda_cost:.3f}".replace(".", "_")


def train_dqn(lambda_cost: float, total_timesteps: int, seed: int) -> None:
    cmd = [
        sys.executable, "scripts/10_train_dqn.py",
        "--lambda-cost",     str(lambda_cost),
        "--total-timesteps", str(total_timesteps),
        "--seed",            str(seed),
    ]
    logger.info("[DQN] Training: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def evaluate_dqn(run_dir: Path) -> None:
    cmd = [
        sys.executable, "scripts/11_evaluate_dqn.py",
        "--run-dir", str(run_dir),
    ]
    logger.info("[DQN] Evaluating: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def train_ppo(lambda_cost: float, total_timesteps: int, seed: int) -> None:
    cmd = [
        sys.executable, "scripts/10b_train_ppo.py",
        "--lambda-cost",     str(lambda_cost),
        "--total-timesteps", str(total_timesteps),
        "--seed",            str(seed),
    ]
    logger.info("[PPO] Training: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def evaluate_ppo(run_dir: Path) -> None:
    cmd = [
        sys.executable, "scripts/11b_evaluate_ppo.py",
        "--run-dir", str(run_dir),
    ]
    logger.info("[PPO] Evaluating: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def collect_results(run_dir: Path) -> dict:
    with (run_dir / "test_results.json").open(encoding="utf-8") as fh:
        results = json.load(fh)
    m = results["metrics"]
    return {
        "lambda_cost":        results["lambda_cost"],
        "auc_point":          m["auc_macro_ovr"]["point"],
        "auc_ci_low":         m["auc_macro_ovr"]["ci_low"],
        "auc_ci_high":        m["auc_macro_ovr"]["ci_high"],
        "accuracy":           m["accuracy"]["point"],
        "balanced_accuracy":  m["balanced_accuracy"]["point"],
        "f1_macro":           m["f1_macro"]["point"],
        "mean_cost":          m["mean_cost"]["point"],
        "mean_length":        m["mean_length"]["point"],
        "modality_usage":     results["modality_usage"],
    }


def plot_pareto(
    dqn_df: pd.DataFrame,
    ppo_df: pd.DataFrame,
    static_all: pd.DataFrame,
    static_front: pd.DataFrame,
    bc_result: dict | None,
    output_dir: Path,
) -> None:
    """Generate the central comparison figure."""
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)

    # 1. All 64 static subsets — light gray scatter with CIs
    yerr_static = [
        static_all["auc_macro_point"] - static_all["auc_macro_ci_low"],
        static_all["auc_macro_ci_high"] - static_all["auc_macro_point"],
    ]
    ax.errorbar(
        static_all["cost"], static_all["auc_macro_point"], yerr=yerr_static,
        fmt="o", alpha=0.35, capsize=2,
        color="#888888", ecolor="#cccccc", markersize=4,
        label=f"Static subsets (n={len(static_all)})",
        zorder=1,
    )

    # 2. Static Pareto frontier — red line
    front_sorted = static_front.sort_values("cost")
    ax.plot(
        front_sorted["cost"], front_sorted["auc_macro_point"],
        marker="s", color="#cc3333", linewidth=2, markersize=8,
        label=f"Static Pareto frontier (n={len(front_sorted)})",
        zorder=3,
    )

    # 3. DQN frontier — blue
    if len(dqn_df) > 0:
        dqn_sorted = dqn_df.sort_values("mean_cost")
        yerr_dqn = [
            dqn_sorted["auc_point"] - dqn_sorted["auc_ci_low"],
            dqn_sorted["auc_ci_high"] - dqn_sorted["auc_point"],
        ]
        ax.errorbar(
            dqn_sorted["mean_cost"], dqn_sorted["auc_point"], yerr=yerr_dqn,
            fmt="o-", color="#2266cc", ecolor="#88aadd",
            linewidth=2, markersize=8, capsize=3,
            label=f"DQN sweep (n={len(dqn_sorted)} lambdas)",
            zorder=4,
        )
        for _, row in dqn_sorted.iterrows():
            ax.annotate(
                f"λ={row['lambda_cost']:g}",
                xy=(row["mean_cost"], row["auc_point"]),
                xytext=(6, -12), textcoords="offset points",
                fontsize=7.5, color="#1a4a99",
            )

    # 4. PPO frontier — purple
    if len(ppo_df) > 0:
        ppo_sorted = ppo_df.sort_values("mean_cost")
        yerr_ppo = [
            ppo_sorted["auc_point"] - ppo_sorted["auc_ci_low"],
            ppo_sorted["auc_ci_high"] - ppo_sorted["auc_point"],
        ]
        ax.errorbar(
            ppo_sorted["mean_cost"], ppo_sorted["auc_point"], yerr=yerr_ppo,
            fmt="^-", color="#7a3e9d", ecolor="#b89dd2",
            linewidth=2, markersize=8, capsize=3,
            label=f"MaskablePPO sweep (n={len(ppo_sorted)} lambdas)",
            zorder=4,
        )
        for _, row in ppo_sorted.iterrows():
            ax.annotate(
                f"λ={row['lambda_cost']:g}",
                xy=(row["mean_cost"], row["auc_point"]),
                xytext=(6, 6), textcoords="offset points",
                fontsize=7.5, color="#5a2475",
            )

    # 5. BC — green star
    if bc_result is not None:
        bc_m = bc_result["metrics"]
        bc_cost = bc_m["mean_cost"]["point"]
        bc_auc  = bc_m["auc_macro_ovr"]["point"]
        bc_lo   = bc_m["auc_macro_ovr"]["ci_low"]
        bc_hi   = bc_m["auc_macro_ovr"]["ci_high"]
        ax.errorbar(
            [bc_cost], [bc_auc],
            yerr=[[bc_auc - bc_lo], [bc_hi - bc_auc]],
            fmt="*", color="#2a9d4f", ecolor="#88c89c",
            markersize=18, capsize=3,
            label="Behavior Cloning",
            zorder=5,
        )

    ax.set_xlabel("Mean acquisition cost (relative units)")
    ax.set_ylabel("AUC macro (one-vs-rest, ternary)")
    ax.set_title(
        "Cost–precision Pareto frontier: static feature-subset vs reinforcement learning\n"
        "(clean predictor set, label-leaking CDRSB and FAQ excluded)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0.45, 1.0)

    fig.tight_layout()

    out_png = output_dir / "pareto_rl_vs_static.png"
    out_pdf = output_dir / "pareto_rl_vs_static.pdf"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s and %s", out_png, out_pdf)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",        type=Path, default=Path("."))
    parser.add_argument("--dqn-dir",     type=Path, default=Path("runs/dqn"))
    parser.add_argument("--ppo-dir",     type=Path, default=Path("runs/ppo"))
    parser.add_argument("--static-dir",  type=Path, default=Path("runs/subset_sweep_clean"))
    parser.add_argument("--bc-dir",      type=Path, default=Path("runs/bc"))
    parser.add_argument("--figures-dir", type=Path, default=Path("runs/figures"))
    parser.add_argument("--lambdas",     type=float, nargs="+", default=DEFAULT_LAMBDAS)
    parser.add_argument("--dqn-timesteps", type=int, default=50_000)
    parser.add_argument("--ppo-timesteps", type=int, default=100_000)
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-reeval",  action="store_true")
    parser.add_argument("--skip-dqn",      action="store_true",
                        help="Skip the DQN branch entirely.")
    parser.add_argument("--skip-ppo",      action="store_true",
                        help="Skip the PPO branch entirely.")
    args = parser.parse_args()

    setup_logging()
    logger.info("Sweep lambdas: %s", args.lambdas)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.dqn_dir.mkdir(parents=True, exist_ok=True)
    args.ppo_dir.mkdir(parents=True, exist_ok=True)

    # ---- DQN branch ------------------------------------------------------
    dqn_rows: list[dict] = []
    if not args.skip_dqn:
        for lc in args.lambdas:
            run_dir   = args.dqn_dir / lambda_tag(lc)
            model_p   = run_dir / "dqn_model.zip"
            results_p = run_dir / "test_results.json"

            if model_p.exists() and not args.force_retrain:
                logger.info("[DQN] lambda=%g — model exists, skipping training", lc)
            else:
                train_dqn(lc, args.dqn_timesteps, args.seed)

            if results_p.exists() and not args.force_reeval:
                logger.info("[DQN] lambda=%g — eval exists, skipping eval", lc)
            else:
                evaluate_dqn(run_dir)

            dqn_rows.append(collect_results(run_dir))

    # ---- PPO branch ------------------------------------------------------
    ppo_rows: list[dict] = []
    if not args.skip_ppo:
        for lc in args.lambdas:
            run_dir   = args.ppo_dir / lambda_tag(lc)
            model_p   = run_dir / "ppo_model.zip"
            results_p = run_dir / "test_results.json"

            if model_p.exists() and not args.force_retrain:
                logger.info("[PPO] lambda=%g — model exists, skipping training", lc)
            else:
                train_ppo(lc, args.ppo_timesteps, args.seed)

            if results_p.exists() and not args.force_reeval:
                logger.info("[PPO] lambda=%g — eval exists, skipping eval", lc)
            else:
                evaluate_ppo(run_dir)

            ppo_rows.append(collect_results(run_dir))

    # ---- Persist flat CSVs -----------------------------------------------
    dqn_df = pd.DataFrame(dqn_rows)
    ppo_df = pd.DataFrame(ppo_rows)

    if len(dqn_df) > 0:
        dqn_csv = args.dqn_dir / "sweep_results.csv"
        dqn_df.drop(columns=["modality_usage"]).to_csv(dqn_csv, index=False)
        logger.info("Wrote %s", dqn_csv)
    if len(ppo_df) > 0:
        ppo_csv = args.ppo_dir / "sweep_results.csv"
        ppo_df.drop(columns=["modality_usage"]).to_csv(ppo_csv, index=False)
        logger.info("Wrote %s", ppo_csv)

    # ---- Load static + BC ------------------------------------------------
    static_all   = pd.read_csv(args.static_dir / "results.csv")
    static_front = pd.read_csv(args.static_dir / "pareto.csv")

    bc_result = None
    bc_path = args.bc_dir / "test_results.json"
    if bc_path.exists():
        with bc_path.open(encoding="utf-8") as fh:
            bc_result = json.load(fh)
        logger.info("Loaded BC reference from %s", bc_path)

    # ---- Generate the figure ---------------------------------------------
    plot_pareto(dqn_df, ppo_df, static_all, static_front, bc_result, args.figures_dir)

    # ---- Console summary -------------------------------------------------
    def _print_table(name: str, df: pd.DataFrame) -> None:
        if len(df) == 0:
            return
        print(f"\n=== {name} sweep ===")
        print(f"{'lambda':>8} {'mean_cost':>10} {'mean_length':>11} {'AUC':>8} {'95% CI':>22} {'acc':>7}")
        print("-" * 76)
        for _, row in df.sort_values("mean_cost").iterrows():
            print(
                f"{row['lambda_cost']:>8.3f} "
                f"{row['mean_cost']:>10.2f} "
                f"{row['mean_length']:>11.2f} "
                f"{row['auc_point']:>8.3f} "
                f"[{row['auc_ci_low']:>6.3f}, {row['auc_ci_high']:>6.3f}] "
                f"{row['accuracy']:>7.3f}"
            )

    _print_table("DQN", dqn_df)
    _print_table("MaskablePPO", ppo_df)

    print(f"\nFigure saved to: {args.figures_dir / 'pareto_rl_vs_static.png'}")


if __name__ == "__main__":
    main()