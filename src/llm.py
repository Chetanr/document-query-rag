from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from anthropic import Anthropic

from .chunking import Chunk

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    pass


@dataclass
class Citation:
    """A passage the model quoted, identified by its position in ``documents``."""

    document_index: int
    cited_text: str


@dataclass
class GeneratedAnswer:
    """Answer text with ``[n]`` markers; ``citations[n - 1]`` backs marker ``[n]``."""

    text: str
    citations: list[Citation] = field(default_factory=list)


class LLM:
    def generate(
        self, system: str, question: str, documents: list[Chunk]
    ) -> GeneratedAnswer:
        raise NotImplementedError


def document_title(chunk: Chunk) -> str:
    return f"{chunk.source} > {chunk.section}" if chunk.section else chunk.source


def build_user_content(question: str, documents: list[Chunk]) -> list[dict[str, Any]]:
    """One citable document block per chunk, followed by the question."""
    blocks: list[dict[str, Any]] = [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": chunk.text},
            "title": document_title(chunk),
            # The API requires citations on all document blocks or on none.
            "citations": {"enabled": True},
        }
        for chunk in documents
    ]
    blocks.append({"type": "text", "text": question})
    return blocks


def parse_cited_answer(content: list[Any]) -> GeneratedAnswer:
    """Join text blocks, appending a [n] marker after each cited passage.

    Repeated quotes of the same passage share one number.
    """
    numbers: dict[tuple[int, str], int] = {}
    citations: list[Citation] = []
    parts: list[str] = []

    for block in content:
        if block.type != "text":
            continue
        markers = []
        for cited in getattr(block, "citations", None) or []:
            document_index = getattr(cited, "document_index", None)
            if document_index is None:
                continue
            key = (document_index, cited.cited_text)
            if key not in numbers:
                citations.append(Citation(document_index, cited.cited_text))
                numbers[key] = len(citations)
            marker = f"[{numbers[key]}]"
            if marker not in markers:
                markers.append(marker)
        parts.append(block.text)
        if markers:
            parts.append(" " + "".join(markers))

    return GeneratedAnswer(text="".join(parts).strip(), citations=citations)


class AnthropicLLM(LLM):
    def __init__(self, model: str | None, api_key: str | None, max_tokens: int):
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self._client: Anthropic | None = None

    def _get_client(self) -> Anthropic:
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def generate(
        self, system: str, question: str, documents: list[Chunk]
    ) -> GeneratedAnswer:
        if not self.api_key:
            logger.error("ANTHROPIC_API_KEY not set. Cannot generate answer.")
            raise LLMConfigurationError("Set ANTHROPIC_API_KEY to use the ask endpoint")
        if not self.model:
            raise LLMConfigurationError("Set ANTHROPIC_MODEL in the .env file")

        response = self._get_client().messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[
                {"role": "user", "content": build_user_content(question, documents)}
            ],
        )
        answer = parse_cited_answer(response.content)
        if not answer.text:
            logger.warning("Anthropic returned an empty answer")
            raise RuntimeError("Anthropic returned an empty answer")
        return answer
