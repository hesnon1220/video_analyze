from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _reset_settings_cache(monkeypatch):
    from auto_amv.core.settings import get_settings

    monkeypatch.setenv("AUTO_AMV_RECOVER_JOBS", "false")
    monkeypatch.setenv("AUTO_AMV_MIN_FREE_GB", "0")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

