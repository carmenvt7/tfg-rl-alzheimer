from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Class label space — fixed for the whole project.
CLASS_LABELS: tuple[str, ...] = ("NC", "MCI", "AD")
LABEL_TO_INT: dict[str, int] = {label: idx for idx, label in enumerate(CLASS_LABELS)}
INT_TO_LABEL: dict[int, str] = {idx: label for label, idx in LABEL_TO_INT.items()}


@dataclass(frozen=True)
class ModalitySpec:
    name: str
    cost: float
    description: str
    features: tuple[str, ...]
    leaky_features: tuple[str, ...] = ()

    def clean_features(self) -> tuple[str, ...]:
        """Features for prediction with leaky ones removed."""
        return tuple(f for f in self.features if f not in self.leaky_features)


@dataclass(frozen=True)
class CohortConfig:
    """Resolved cohort configuration loaded from YAML."""

    name: str
    description: str
    label_mapping: dict[str, list[str]]
    demographics: tuple[str, ...]
    modalities: tuple[ModalitySpec, ...]
    excluded_modalities: dict[str, str]
    paths: dict[str, str]
    seed: int

    @property
    def modality_names(self) -> tuple[str, ...]:
        return tuple(m.name for m in self.modalities)

    @property
    def cost_vector(self) -> dict[str, float]:
        return {m.name: m.cost for m in self.modalities}

    def features_of(self, modality_name: str) -> tuple[str, ...]:
        for m in self.modalities:
            if m.name == modality_name:
                return m.features
        raise KeyError(f"Unknown modality: {modality_name}")

    def all_acquirable_features(self) -> tuple[str, ...]:
        """All features across all modalities, in modality declaration order."""
        out: list[str] = []
        for m in self.modalities:
            out.extend(m.features)
        return tuple(out)

    def all_leaky_features(self) -> tuple[str, ...]:
        """All flagged-leaky features across all modalities (e.g. CDRSB, FAQ)."""
        out: list[str] = []
        for m in self.modalities:
            out.extend(m.leaky_features)
        return tuple(out)

    def features_of_clean(self, modality_name: str) -> tuple[str, ...]:
        """Like `features_of` but with that modality's leaky features removed."""
        for m in self.modalities:
            if m.name == modality_name:
                return m.clean_features()
        raise KeyError(f"Unknown modality: {modality_name}")


def load_feature_config(yaml_path: str | Path) -> CohortConfig:
    """Load `configs/cohort.yaml` and return a typed `CohortConfig`."""
    yaml_path = Path(yaml_path)
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    modalities = tuple(
        ModalitySpec(
            name=name,
            cost=float(spec["cost"]),
            description=str(spec["description"]),
            features=tuple(spec["features"]),
            leaky_features=tuple(spec.get("leaky_features", [])),
        )
        for name, spec in raw["modalities"].items()
    )

    return CohortConfig(
        name=raw["cohort"]["name"],
        description=raw["cohort"]["description"],
        label_mapping={k: list(v) for k, v in raw["label_mapping"].items()},
        demographics=tuple(raw["demographics"]),
        modalities=modalities,
        excluded_modalities={k: str(v["reason"]) for k, v in raw["excluded_modalities"].items()},
        paths=dict(raw["paths"]),
        seed=int(raw["seed"]),
    )


def feature_columns_in_order(cfg: CohortConfig) -> list[str]:
    cols: list[str] = list(cfg.demographics)
    for m in cfg.modalities:
        cols.extend(m.features)
    return cols
