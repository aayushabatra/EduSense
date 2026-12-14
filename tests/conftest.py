import os

import pytest
from fastapi.testclient import TestClient

from edusense.api.config import Settings
from edusense.api.db import Base
from edusense.api.main import create_app

# CI sets this to run the same tests against PostgreSQL; locally they use in-memory SQLite.
TEST_DATABASE_URL = os.environ.get("EDUSENSE_TEST_DATABASE_URL", "sqlite:///:memory:")


@pytest.fixture
def make_client():
    clients = []

    def _make(**overrides) -> TestClient:
        settings = Settings(database_url=TEST_DATABASE_URL, **overrides)
        app = create_app(settings)
        Base.metadata.drop_all(app.state.db.engine)  # every test starts from empty tables
        client = TestClient(app)
        client.__enter__()  # runs the lifespan, which creates the tables
        clients.append(client)
        return client

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()
