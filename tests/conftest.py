"""Fixtures shared by several test modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.bundle import build_bundle, save_bundle
from src.evaluate import Calibration
from src.features import build_features
from src.model import ModelParams, fit_boosters, training_mask
from tests.test_features import make_matches

FAST = ModelParams(n_estimators=25, num_leaves=4, min_child_samples=10, num_threads=1)


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A small trained model bundle and the features table it was trained on."""
    root = tmp_path_factory.mktemp("artifacts")
    features = build_features(make_matches(n_teams=16, seasons=7, seed=3))
    mask = training_mask(features)
    last = features.loc[mask, "date"].max()
    boosters = fit_boosters(
        features, mask, FAST, as_of=last + pd.Timedelta(1, unit="D")
    )
    bundle = build_bundle(
        boosters,
        Calibration(scale_home=1.02, scale_away=0.97, rho=-0.06),
        FAST,
        trained_through=last,
        n_train_rows=int(mask.sum()),
        metrics={},
    )
    save_bundle(bundle, root / "xg_model.pkl")
    features.to_parquet(root / "features.parquet", index=False)
    return {"model": root / "xg_model.pkl", "features": root / "features.parquet"}
