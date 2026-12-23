from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_raw_tadpole(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw TADPOLE CSV not found at {csv_path}. "
            f"Ensure the file is placed in data/raw/ (gitignored, DUA-protected)."
        )

    logger.info("Loading raw TADPOLE from %s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    logger.info("Loaded raw TADPOLE: %d rows × %d cols", len(df), df.shape[1])
    return df
