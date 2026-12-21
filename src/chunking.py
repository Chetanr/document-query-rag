import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    section: str = ""


def chunk_document(
    source: str,
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[Chunk]:
    """Split a Markdown (or plain text) document into heading-aware chunks.

    Each heading starts a new section. Every chunk is prefixed with the path of
    headings it sits under (e.g. "Guide > Installation"). Sections that are too
    long are split on paragraphs, and a paragraph that is still too long is
    split by characters with ``overlap``.
    """
    if chunk_size <= 0:
        logger.error("Invalid chunk_size value. Must be greater than zero.")
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        logger.error("Invalid overlap value. Must be between zero and chunk_size.")
        raise ValueError("overlap must be between zero and chunk_size")

    pieces: list[tuple[str, str]] = []
    for path, body in _sections(text):
        prefix = " > ".join(path)
        pieces.extend(
            (prefix, piece)
            for piece in _split_section(prefix, body, chunk_size, overlap)
        )
    return [
        Chunk(text=chunk_text, source=source, index=index, section=section)
        for index, (section, chunk_text) in enumerate(pieces)
    ]


def _sections(text: str) -> list[tuple[list[str], str]]:
    """Return (heading path, body) for every section with a non-empty body."""
    sections = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(([title for _, title in stack], content))
        body.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            title = _clean_heading(match.group(2))
            if title:
                stack.append((level, title))
        else:
            body.append(line)
    flush()
    return sections


def _clean_heading(title: str) -> str:
    return title.replace("**", "").replace("__", "").strip()


def _split_section(prefix: str, body: str, chunk_size: int, overlap: int) -> list[str]:
    head = f"{prefix}\n\n" if prefix else ""
    if len(head) + len(body) <= chunk_size:
        return [head + body]

    budget = chunk_size - len(head)
    if budget <= overlap:
        # Heading path leaves no room for content; drop it rather than fail.
        head, budget = "", chunk_size

    pieces: list[str] = []
    current = ""
    for paragraph in _PARAGRAPH_BREAK.split(body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= budget:
            current = candidate
            continue
        if current:
            pieces.append(current)
            current = ""
        if len(paragraph) <= budget:
            current = paragraph
        else:
            pieces.extend(_split_chars(paragraph, budget, overlap))
    if current:
        pieces.append(current)
    return [head + piece for piece in pieces]


def _split_chars(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sliding character window; used only for paragraphs too long to fit."""
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return pieces
