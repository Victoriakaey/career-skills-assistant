"""Shared fixtures. Every test gets its own empty state directory, so enrollments written
by one test can never change the starting point of another (seed data/ is read-only)."""
import pytest

from assistant.data import DataStore
from assistant.tools import Session


@pytest.fixture
def store(tmp_path):
    return DataStore(state_dir=tmp_path / "state")


@pytest.fixture
def make_session(store):
    def _make(user_id: str = "E001") -> Session:
        return Session(user_id=user_id, store=store)
    return _make


@pytest.fixture(autouse=True)
def _traces_in_tmp(tmp_path, monkeypatch):
    """Never write test traces into the repo's traces/ folder."""
    from assistant import config
    monkeypatch.setattr(config, "TRACE_DIR", tmp_path / "traces")
