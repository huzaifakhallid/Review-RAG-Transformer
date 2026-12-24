import pytest
from fastapi.testclient import TestClient

from review_rag.api import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def pipeline(client):
    return client.app.state.pipeline
