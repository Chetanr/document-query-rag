import pytest

from src.utils import toxicity


class FakeModel:
    def __init__(self, score: float):
        self.score = score

    def predict(self, text: str) -> dict[str, float]:
        return {"toxicity": self.score}


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.49, False), (0.5, True), (0.9, True)],
)
def test_check_toxicity_uses_toxicity_score(
    monkeypatch: pytest.MonkeyPatch,
    score: float,
    expected: bool,
):
    monkeypatch.setattr(toxicity, "_load_model", lambda model_name: FakeModel(score))

    assert toxicity.check_toxicity("sample text", 0.5, "original") is expected


def test_check_toxicity_respects_custom_threshold(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(toxicity, "_load_model", lambda model_name: FakeModel(0.7))

    assert toxicity.check_toxicity("x", 0.8, "original") is False
    assert toxicity.check_toxicity("x", 0.6, "original") is True


def test_check_toxicity_loads_the_configured_model(monkeypatch: pytest.MonkeyPatch):
    loaded = []

    def fake_load_model(model_name: str) -> FakeModel:
        loaded.append(model_name)
        return FakeModel(0.1)

    monkeypatch.setattr(toxicity, "_load_model", fake_load_model)

    toxicity.check_toxicity("x", 0.5, "multilingual")

    assert loaded == ["multilingual"]
