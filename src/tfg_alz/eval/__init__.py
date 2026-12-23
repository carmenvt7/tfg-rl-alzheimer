"""Evaluation: metrics, subject-level bootstrap, Pareto frontier utilities."""

from tfg_alz.eval.bootstrap import BootstrapResults, MetricWithCI, cluster_bootstrap_metrics
from tfg_alz.eval.metrics import ClassificationMetrics, compute_metrics, confusion_matrix_3class

__all__ = [
    "ClassificationMetrics",
    "compute_metrics",
    "confusion_matrix_3class",
    "MetricWithCI",
    "BootstrapResults",
    "cluster_bootstrap_metrics",
]
