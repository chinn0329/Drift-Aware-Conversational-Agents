import pytest
from src.intervention import policy


@pytest.fixture(autouse=True)
def default_detector_mode(monkeypatch):
    """Tests must not depend on BATCH_TRIGGER set in the shell."""
    monkeypatch.setattr(policy, "TRIGGER_MODE", "detector")