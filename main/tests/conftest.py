from pathlib import Path
import atexit
import os
import shutil
import sys
import tempfile

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate module-level app creation before any test imports auto_amv.api.app.
_TEST_ROOT = Path(tempfile.mkdtemp(prefix="auto-amv-tests-"))
(_TEST_ROOT / "main" / "configs").mkdir(parents=True)
shutil.copy(ROOT.parent / "configs" / "default.yaml", _TEST_ROOT / "main" / "configs" / "default.yaml")
os.environ["AUTO_AMV_ROOT"] = str(_TEST_ROOT)
os.environ["AUTO_AMV_RECOVER_JOBS"] = "false"
os.environ["AUTO_AMV_MIN_FREE_GB"] = "0"
os.environ["AUTO_AMV_MODEL_DOWNLOAD"] = "false"
os.environ["AUTO_AMV_ERROR_REPORT_URL"] = ""
os.environ["AUTO_AMV_LYRICS_SOURCES"] = "none"
atexit.register(shutil.rmtree, str(_TEST_ROOT), ignore_errors=True)


@pytest.fixture(autouse=True)
def _reset_settings_cache(monkeypatch):
    from auto_amv.core.settings import get_settings

    monkeypatch.setenv("AUTO_AMV_RECOVER_JOBS", "false")
    monkeypatch.setenv("AUTO_AMV_MIN_FREE_GB", "0")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

