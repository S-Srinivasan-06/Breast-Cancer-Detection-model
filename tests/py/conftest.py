import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True, scope="session")
def _chdir_root():
    """The pipeline uses repo-relative paths (data.csv, model/)."""
    old = os.getcwd()
    os.chdir(ROOT)
    yield
    os.chdir(old)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the full CV pipeline")
