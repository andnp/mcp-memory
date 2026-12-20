from __future__ import annotations

import pytest

from mcp_memory.storage.postgres_connection import PostgresConnectionManager
from mcp_memory.storage.postgres_curation_store import PostgresCurationStore
from tests.small.curation_repository_contract import assert_curation_repository_contract

pytestmark = pytest.mark.medium


def test_postgres_curation_repository_contract(postgres_manager: PostgresConnectionManager) -> None:
    assert_curation_repository_contract(lambda: PostgresCurationStore(postgres_manager))
