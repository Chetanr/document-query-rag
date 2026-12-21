"""Citation sources: chunk sections, Claude citation parsing, and the /ask shape."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import api
from src.chunking import Chunk, chunk_document
from src.llm import AnthropicLLM, Citation, GeneratedAnswer, parse_cited_answer
from src.pipeline import RAGPipeline
from src.vectorstore import VectorStore


def text_block(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


def char_citation(document_index, cited_text):
    return SimpleNamespace(
        type="char_location",
        document_index=document_index,
        cited_text=cited_text,
        start_char_index=0,
        end_char_index=len(cited_text),
    )


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.1] for _ in texts]

    def embed_query(self, text):
        return [0.1]


class FixedStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def query(self, text, k, embedding):
        return self.chunks


class FixedLLM:
    def __init__(self, answer):
        self.answer = answer

    def generate(self, system, question, documents):
        return self.answer


CHUNKS = [
    Chunk(
        text="Guide > Install\n\nRun pip.",
        source="guide.md",
        index=1,
        section="Guide > Install",
    ),
    Chunk(text="Plain notes.", source="notes.txt", index=0, section=""),
]


def test_chunk_document_records_heading_path_as_section():
    text = "Preamble.\n\n# Guide\n\nIntro.\n\n## Install\n\nRun pip."

    chunks = chunk_document("guide.md", text, chunk_size=800, overlap=100)

    assert [chunk.section for chunk in chunks] == ["", "Guide", "Guide > Install"]


def test_chunk_document_keeps_section_when_heading_prefix_is_dropped():
    # A heading path longer than the chunk budget is left out of the text.
    chunks = chunk_document(
        "g.md", "# " + "H" * 48 + "\n\n" + "x" * 60, chunk_size=50, overlap=5
    )

    assert all(not chunk.text.startswith("H") for chunk in chunks)
    assert all(chunk.section == "H" * 48 for chunk in chunks)


def test_vector_store_round_trips_section_and_defaults_missing_to_empty():
    class Collection:
        def upsert(self, **kwargs):
            self.metadatas = kwargs["metadatas"]

        def query(self, **kwargs):
            return {
                "documents": [["new", "old"]],
                "metadatas": [
                    [self.metadatas[0], {"source": "old.md", "chunk_index": "3"}]
                ],
            }

    store = VectorStore(Collection())
    store.upsert([CHUNKS[0]], [[0.1]])

    new, old = store.query("q", k=2, embedding=[0.1])

    assert new.section == "Guide > Install"
    assert old.section == ""


def test_anthropic_llm_sends_citable_documents_and_marks_cited_passages(
    monkeypatch: pytest.MonkeyPatch,
):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            content=[
                text_block("Install with "),
                text_block("pip", [char_citation(0, "Run pip.")]),
                text_block(
                    ", as the notes confirm",
                    [char_citation(0, "Run pip."), char_citation(1, "Plain notes.")],
                ),
                text_block("."),
            ]
        )

    monkeypatch.setattr(
        "src.llm.Anthropic",
        lambda api_key: SimpleNamespace(messages=SimpleNamespace(create=create)),
    )

    answer = AnthropicLLM(model="m", api_key="k", max_tokens=4096).generate(
        system="S", question="How do I install?", documents=CHUNKS
    )

    content = sent["messages"][0]["content"]
    assert content[0] == {
        "type": "document",
        "source": {
            "type": "text",
            "media_type": "text/plain",
            "data": "Guide > Install\n\nRun pip.",
        },
        "title": "guide.md > Guide > Install",
        "citations": {"enabled": True},
    }
    assert content[1]["title"] == "notes.txt"
    assert content[1]["citations"] == {"enabled": True}
    assert content[2] == {"type": "text", "text": "How do I install?"}
    assert answer == GeneratedAnswer(
        text="Install with pip [1], as the notes confirm [1][2].",
        citations=[Citation(0, "Run pip."), Citation(1, "Plain notes.")],
    )


def test_parse_cited_answer_ignores_non_text_blocks_and_unindexed_citations():
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        text_block("Answer", [SimpleNamespace(type="web", cited_text="x")]),
    ]

    assert parse_cited_answer(content) == GeneratedAnswer(text="Answer")


def test_pipeline_maps_citations_to_chunk_sources_and_drops_unknown_indexes():
    llm = FixedLLM(
        GeneratedAnswer(
            text="Run pip [1]. Notes [2]. Bogus [3].",
            citations=[
                Citation(0, "Run pip."),
                Citation(1, "Plain notes."),
                Citation(7, "nowhere"),
            ],
        )
    )
    pipeline = RAGPipeline(
        FakeEmbedder(),
        FixedStore(CHUNKS),
        llm,
        top_k=2,
        chunk_size=800,
        chunk_overlap=100,
    )

    result = pipeline.ask("How?")

    assert [
        (c.id, c.source, c.section, c.chunk_index, c.quote) for c in result.citations
    ] == [
        (1, "guide.md", "Guide > Install", 1, "Run pip."),
        (2, "notes.txt", "", 0, "Plain notes."),
    ]


def test_ask_endpoint_returns_citations(monkeypatch: pytest.MonkeyPatch):
    llm = FixedLLM(
        GeneratedAnswer(text="Run pip [1].", citations=[Citation(0, "Run pip.")])
    )
    pipeline = RAGPipeline(
        FakeEmbedder(),
        FixedStore(CHUNKS),
        llm,
        top_k=2,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ask", json={"question": "How?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Run pip [1].",
        "citations": [
            {
                "id": 1,
                "source": "guide.md",
                "section": "Guide > Install",
                "chunk_index": 1,
                "quote": "Run pip.",
            }
        ],
    }
