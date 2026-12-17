import pytest

from fraud_triage import data


@pytest.fixture(scope="session")
def extract():
    return data.load_extract()


@pytest.fixture(scope="session")
def full():
    if not data.RAW_PATH.exists():  # ci and fresh clones may not have the 70 mb file
        pytest.skip("full dataset not downloaded")
    return data.load_full(fetch=False)
