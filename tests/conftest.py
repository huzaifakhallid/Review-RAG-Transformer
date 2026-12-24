import pytest

from review_rag.search import HybridSearch


@pytest.fixture(scope="session")
def search() -> HybridSearch:
    return HybridSearch.load()
