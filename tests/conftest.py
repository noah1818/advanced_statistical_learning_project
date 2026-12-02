"""Tests use synthetic contracts, so they must not see the frozen hand-in split."""

import pytest

import config


@pytest.fixture(autouse=True)
def unfrozen_split(monkeypatch):
    for name in ("VALIDATION_START_MS", "TEST_START_MS", "TEST_END_MS"):
        monkeypatch.setattr(config, name, None)
