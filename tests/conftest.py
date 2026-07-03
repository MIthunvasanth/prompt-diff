import pytest

from pdrift.decorator import clear_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    """Each test starts with an empty suite registry."""
    clear_registry()
    yield
    clear_registry()
