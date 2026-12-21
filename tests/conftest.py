from types import SimpleNamespace

import pytest

from src import api
from src.config import Settings
from src.utils import toxicity as real_toxicity


class ToxicityStub:
    """Stands in for src.utils.toxicity.check_toxicity; records calls."""

    def __init__(self) -> None:
        self.result = False
        self.calls: list[tuple[str, float, str]] = []

    def __call__(self, text: str, threshold: float, model_name: str) -> bool:
        self.calls.append((text, threshold, model_name))
        return self.result


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        anthropic_api_key="test-key",
        anthropic_model="test-model",
        anthropic_max_tokens=4096,
        top_k=3,
        toxicity_threshold=0.5,
        toxicity_model="test-toxicity-model",
        embedding_model="test-embedding-model",
        chunk_size=800,
        chunk_overlap=100,
        max_question_length=2000,
    )


VALID_ENV = {
    "ANTHROPIC_API_KEY": "test-key",
    "ANTHROPIC_MODEL": "test-model",
    "ANTHROPIC_MAX_TOKENS": "4096",
    "TOP_K": "3",
    "TOXICITY_THRESHOLD": "0.5",
    "TOXICITY_MODEL": "test-toxicity-model",
    "EMBEDDING_MODEL": "test-embedding-model",
    "CHUNK_SIZE": "800",
    "CHUNK_OVERLAP": "100",
    "MAX_QUESTION_LENGTH": "2000",
}


@pytest.fixture
def valid_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Set every variable Settings.from_env() requires; tests override one."""
    for name, value in VALID_ENV.items():
        monkeypatch.setenv(name, value)
    return dict(VALID_ENV)


@pytest.fixture(autouse=True)
def toxicity_stub(monkeypatch: pytest.MonkeyPatch) -> ToxicityStub:
    """Never load the real Detoxify model in tests."""

    stub = ToxicityStub()
    # Replace the module as seen by api.py only; the real module stays intact
    # so tests/test_toxicity.py can still exercise it with a fake model.
    monkeypatch.setattr(api, "toxicity", SimpleNamespace(check_toxicity=stub))
    return stub


@pytest.fixture(autouse=True)
def forbid_real_toxicity_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_model_loaded(model_name):
        raise AssertionError("Tests must not load the real Detoxify model")

    monkeypatch.setattr(real_toxicity, "_load_model", fail_if_model_loaded)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, test_settings: Settings) -> None:
    """API endpoints get fixed settings instead of reading .env / os.environ."""
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_settings, lambda: test_settings
    )
