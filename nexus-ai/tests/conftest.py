import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models.db import init_db

@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Initialize the test database."""
    init_db()

@pytest.fixture
def client():
    """FastAPI test client."""
    with TestClient(app) as client:
        yield client
