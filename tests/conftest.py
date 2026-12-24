"""Shared pytest fixtures.

Environment is configured *before* any ``src`` import so ``SETTINGS`` (which reads the
environment at import time) points at disposable per-run paths: the suite must never
touch a developer's real ``data/events.db`` or Mongo collection.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="aura-tests-"))
os.environ.setdefault("MONGO_URI", "")          # force the SQLite/JSONL path
os.environ.setdefault("DB_BACKEND", "sqlite")
os.environ["SQLITE_PATH"] = str(_TMP / "events.db")
os.environ["BANDIT_STATE_PATH"] = str(_TMP / "linucb_state.json")
os.environ["LOG_LEVEL"] = os.environ.get("LOG_LEVEL", "WARNING")


@pytest.fixture(scope="session")
def tmp_dir() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session", autouse=True)
def trained_bundle() -> dict:
    """Guarantee a model bundle for the suite (trains in ~2 s if none is present)."""
    from src.config import FEATURES, SETTINGS
    from src.train import train

    if SETTINGS.model_path.exists() and SETTINGS.metrics_path.exists():
        import json

        return json.loads(SETTINGS.metrics_path.read_text())

    data = SETTINGS.labels_dir / "features.csv"
    if not data.exists():
        pytest.skip("no models/*.pkl and no data/labels/features.csv — run scripts/build_dataset.sh")
    summary = train(data, out_dir=ROOT / "models", search=False, cv_folds=3, save=True)
    assert SETTINGS.model_path.exists(), "training did not write the classifier"
    return summary


@pytest.fixture(scope="session")
def detector(trained_bundle):
    from src.fatigue_detector import FatigueDetector

    det = FatigueDetector()
    yield det
    det.close()


@pytest.fixture(scope="session")
def features_cols() -> list[str]:
    from src.config import FEATURES

    return list(FEATURES.names)
