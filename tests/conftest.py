import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture()
def tmp_db(tmp_path):
    """Fresh settings + empty database in a temporary directory."""
    from ufcpredictor import config, db

    config.reset_settings()
    config.configure(data_dir=tmp_path / "data", offline=False)
    db._initialised.clear()
    db.init_db()
    yield tmp_path / "data"
    config.reset_settings()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("UFCP_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="network test (set UFCP_NETWORK_TESTS=1 to run)")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)
