import pytest

from ftc_stats.field.params import load_params


@pytest.fixture(scope="session")
def P():
    return load_params()
