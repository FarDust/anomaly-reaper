"""Tests for the application settings."""

import pytest
from sqlalchemy import create_engine

from anomaly_reaper.config import Settings


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("postgresql://u:p@db:5432/x", "postgresql+psycopg2://u:p@db:5432/x"),
        ("postgresql+psycopg2://u:p@db/x", "postgresql+psycopg2://u:p@db/x"),
        ("sqlite:///./x.db", "sqlite:///./x.db"),
    ],
)
def test_db_url_names_an_installed_driver(given, expected):
    """The settings URL must load a driver that this project installs."""
    db_url = Settings(db_url=given).db_url

    assert db_url == expected
    create_engine(db_url)
