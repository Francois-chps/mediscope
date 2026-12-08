import os
from collections.abc import Iterator

import pytest

# Same image as docker-compose.yml
PGVECTOR_IMAGE = "pgvector/pgvector:0.8.0-pg17"


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    """A PostgreSQL with pgvector: MEDISCOPE_TEST_DATABASE_URL if set, else a container."""
    if url := os.environ.get("MEDISCOPE_TEST_DATABASE_URL"):
        yield url
        return
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(PGVECTOR_IMAGE, driver=None) as postgres:
        yield postgres.get_connection_url()
