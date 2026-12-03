"""Shared pytest fixtures and paths."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def processed(root) -> Path:
    return root / "data" / "processed"