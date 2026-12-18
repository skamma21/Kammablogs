import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from are_valuation.inputs import apply_revisions, load_original  # noqa: E402
from are_valuation.valuation import run_all  # noqa: E402


@pytest.fixture(scope="session")
def original():
    return load_original()


@pytest.fixture(scope="session")
def revised(original):
    return apply_revisions(original)


@pytest.fixture(scope="session")
def original_results(original):
    return run_all(original)


@pytest.fixture(scope="session")
def revised_results(revised):
    return run_all(revised)
