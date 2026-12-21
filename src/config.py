from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
if load_dotenv(ENV_FILE):
    logger.debug("Loaded environment variables from %s", ENV_FILE)
else:
    logger.debug("No .env file loaded from %s; using process environment", ENV_FILE)


class SettingsError(ValueError):
    pass


def _fail(message: str) -> SettingsError:
    logger.error("Configuration error: %s", message)
    return SettingsError(message)


def _required_str(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        logger.warning("%s is not set", name)
        raise _fail(f"Set {name} in the .env file")
    return value


def _required_int(name: str, requirement: str) -> int:
    value = _required_str(name)
    try:
        return int(value)
    except ValueError as error:
        logger.warning("%s is not a valid integer: %s", name, value)
        raise _fail(f"{name} {requirement}") from error


def _required_positive_int(name: str) -> int:
    requirement = "must be a positive integer"
    number = _required_int(name, requirement)
    if number <= 0:
        logger.warning("%s is not a positive integer: %s", name, number)
        raise _fail(f"{name} {requirement}")
    return number


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None
    anthropic_model: str | None
    anthropic_max_tokens: int
    top_k: int
    toxicity_threshold: float
    toxicity_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    max_question_length: int

    @classmethod
    def from_env(cls) -> Settings:
        top_k = _required_positive_int("TOP_K")

        threshold_value = _required_str("TOXICITY_THRESHOLD")
        try:
            toxicity_threshold = float(threshold_value)
        except ValueError as error:
            logger.warning(
                "TOXICITY_THRESHOLD is not a valid number: %s", threshold_value
            )
            raise _fail(
                "TOXICITY_THRESHOLD must be a number between 0 and 1"
            ) from error
        if not 0 <= toxicity_threshold <= 1:
            logger.warning(
                "TOXICITY_THRESHOLD is not between 0 and 1: %s", threshold_value
            )
            raise _fail("TOXICITY_THRESHOLD must be a number between 0 and 1")

        toxicity_model = _required_str("TOXICITY_MODEL")
        embedding_model = _required_str("EMBEDDING_MODEL")

        chunk_size = _required_positive_int("CHUNK_SIZE")
        overlap_requirement = "must be at least 0 and less than CHUNK_SIZE"
        chunk_overlap = _required_int("CHUNK_OVERLAP", overlap_requirement)
        if not 0 <= chunk_overlap < chunk_size:
            logger.warning("CHUNK_OVERLAP is out of range: %s", chunk_overlap)
            raise _fail(f"CHUNK_OVERLAP {overlap_requirement}")

        max_question_length = _required_positive_int("MAX_QUESTION_LENGTH")
        anthropic_max_tokens = _required_positive_int("ANTHROPIC_MAX_TOKENS")

        # Missing Anthropic credentials don't block startup; /ask returns 503.
        anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        anthropic_model = os.environ.get("ANTHROPIC_MODEL")
        if not anthropic_api_key:
            logger.warning("ANTHROPIC_API_KEY is not set")
        if not anthropic_model:
            logger.warning("ANTHROPIC_MODEL is not set")

        logger.debug(
            "Settings loaded: model=%s, top_k=%d, toxicity_threshold=%s, "
            "chunk_size=%d, chunk_overlap=%d",
            anthropic_model,
            top_k,
            toxicity_threshold,
            chunk_size,
            chunk_overlap,
        )
        return cls(
            anthropic_api_key=anthropic_api_key,
            anthropic_model=anthropic_model,
            anthropic_max_tokens=anthropic_max_tokens,
            top_k=top_k,
            toxicity_threshold=toxicity_threshold,
            toxicity_model=toxicity_model,
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_question_length=max_question_length,
        )
