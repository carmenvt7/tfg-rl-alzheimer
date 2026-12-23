from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tfg_alz.eval.metrics import ClassificationMetrics, compute_metrics


@dataclass(frozen=True)
class MetricWithCI:
    """Single metric estimate with bootstrap percentile CI."""

    point: float
    ci_low: float
    ci_high: float

    def to_dict(self) -> dict[str, float]:
        return {"point": self.point, "ci_low": self.ci_low, "ci_high": self.ci_high}


@dataclass(frozen=True)
class BootstrapResults:
    """All metrics with their CIs."""

    auc_macro: MetricWithCI
    auprc_macro: MetricWithCI
    balanced_accuracy: MetricWithCI
    f1_macro: MetricWithCI
    brier_multi: MetricWithCI
    ece: MetricWithCI
    n_bootstrap: int

    def to_dict(self) -> dict[str, dict[str, float] | int]:
        return {
            "auc_macro": self.auc_macro.to_dict(),
            "auprc_macro": self.auprc_macro.to_dict(),
            "balanced_accuracy": self.balanced_accuracy.to_dict(),
            "f1_macro": self.f1_macro.to_dict(),
            "brier_multi": self.brier_multi.to_dict(),
            "ece": self.ece.to_dict(),
            "n_bootstrap": self.n_bootstrap,
        }


def cluster_bootstrap_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    subject_ids: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResults:
    rng = np.random.default_rng(seed)

    # Point estimate on the original sample
    point = compute_metrics(y_true, y_proba)

    # Build subject → indices map once
    unique_subjects = np.unique(subject_ids)
    subj_to_idx: dict[int, np.ndarray] = {
        int(s): np.where(subject_ids == s)[0] for s in unique_subjects
    }

    # Storage for bootstrap distributions
    metric_names = [
        "auc_macro", "auprc_macro", "balanced_accuracy",
        "f1_macro", "brier_multi", "ece",
    ]
    boot_distrib: dict[str, list[float]] = {m: [] for m in metric_names}

    n_subj = len(unique_subjects)
    for _ in range(n_bootstrap):
        # Resample subjects with replacement
        sampled_subj = rng.choice(unique_subjects, size=n_subj, replace=True)
        # Concatenate the visit indices of all sampled subjects
        idxs = np.concatenate([subj_to_idx[int(s)] for s in sampled_subj])

        m = compute_metrics(y_true[idxs], y_proba[idxs])
        for name in metric_names:
            val = getattr(m, name)
            if not np.isnan(val):
                boot_distrib[name].append(val)

    def make_ci(name: str) -> MetricWithCI:
        arr = np.array(boot_distrib[name])
        if len(arr) == 0:
            return MetricWithCI(
                point=float("nan"), ci_low=float("nan"), ci_high=float("nan")
            )
        lo = float(np.percentile(arr, 100 * (alpha / 2)))
        hi = float(np.percentile(arr, 100 * (1 - alpha / 2)))
        return MetricWithCI(point=getattr(point, name), ci_low=lo, ci_high=hi)

    return BootstrapResults(
        auc_macro=make_ci("auc_macro"),
        auprc_macro=make_ci("auprc_macro"),
        balanced_accuracy=make_ci("balanced_accuracy"),
        f1_macro=make_ci("f1_macro"),
        brier_multi=make_ci("brier_multi"),
        ece=make_ci("ece"),
        n_bootstrap=n_bootstrap,
    )
