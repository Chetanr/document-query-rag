from functools import cache

from detoxify import Detoxify


@cache
def _load_model(model_name: str) -> Detoxify:
    return Detoxify(model_name)


def check_toxicity(text: str, threshold: float, model_name: str) -> bool:
    toxicity_score = _load_model(model_name).predict(text)["toxicity"]
    return toxicity_score >= threshold
