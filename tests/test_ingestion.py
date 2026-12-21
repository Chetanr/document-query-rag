from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import api
from src.chunking import Chunk, chunk_document
from src.config import Settings, SettingsError
from src.llm import AnthropicLLM, GeneratedAnswer, LLMConfigurationError
from src.loaders import load_documents
from src.pipeline import AskResult, RAGPipeline
from src.vectorstore import VectorStore


def test_anthropic_llm_uses_configured_model_and_returns_text(
    monkeypatch: pytest.MonkeyPatch,
):
    class RecordingMessages:
        def __init__(self):
            self.arguments = None

        def create(self, **kwargs):
            self.arguments = kwargs
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="A generated answer.")]
            )

    messages = RecordingMessages()
    client = SimpleNamespace(messages=messages)
    monkeypatch.setattr("src.llm.Anthropic", lambda api_key: client)
    llm = AnthropicLLM(model="configured-model-id", api_key="test-key", max_tokens=1234)

    answer = llm.generate(system="System", question="Question", documents=[])

    assert answer == GeneratedAnswer(text="A generated answer.", citations=[])
    assert messages.arguments == {
        "model": "configured-model-id",
        "max_tokens": 1234,
        "system": "System",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Question"}]}
        ],
    }


def test_anthropic_llm_requires_model_configuration():
    llm = AnthropicLLM(model=None, api_key="test-key", max_tokens=4096)

    with pytest.raises(LLMConfigurationError, match="ANTHROPIC_MODEL"):
        llm.generate(system="System", question="Question", documents=[])


def test_api_data_directories_are_under_project_root():
    project_root = Path(api.__file__).resolve().parents[1]

    assert api.PROJECT_ROOT == project_root
    assert api.DOCS_DIR == project_root / "data" / "docs"
    assert api.CHROMA_DIR == project_root / "data" / "chroma"


def test_pipeline_uses_configured_settings(
    monkeypatch: pytest.MonkeyPatch,
    valid_env,
):
    class RecordingClient:
        def get_or_create_collection(self, name, metadata=None):
            return RecordingCollection()

    monkeypatch.setenv("ANTHROPIC_MODEL", "configured-model-id")
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "1234")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setattr(
        api.chromadb, "PersistentClient", lambda path: RecordingClient()
    )

    pipeline = api.build_pipeline(Settings.from_env())

    assert isinstance(pipeline.llm, AnthropicLLM)
    assert pipeline.llm.model == "configured-model-id"
    assert pipeline.llm.api_key == "test-key"
    assert pipeline.llm.max_tokens == 1234
    assert pipeline.top_k == 3
    assert pipeline.chunk_size == 500
    assert pipeline.chunk_overlap == 50


def test_settings_load_every_required_variable(valid_env):
    settings = Settings.from_env()

    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.anthropic_max_tokens == 4096
    assert settings.max_question_length == 2000
    assert settings.toxicity_model == "test-toxicity-model"


@pytest.mark.parametrize(
    "name",
    [
        "TOP_K",
        "TOXICITY_THRESHOLD",
        "TOXICITY_MODEL",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "MAX_QUESTION_LENGTH",
        "ANTHROPIC_MAX_TOKENS",
    ],
)
def test_settings_require_variable(
    monkeypatch: pytest.MonkeyPatch, valid_env, name: str
):
    monkeypatch.delenv(name)

    with pytest.raises(SettingsError, match=f"Set {name} in the .env file"):
        Settings.from_env()


@pytest.mark.parametrize(
    "name", ["CHUNK_SIZE", "MAX_QUESTION_LENGTH", "ANTHROPIC_MAX_TOKENS"]
)
@pytest.mark.parametrize("value", ["invalid", "0", "-1"])
def test_settings_reject_non_positive_integers(
    monkeypatch: pytest.MonkeyPatch, valid_env, name: str, value: str
):
    monkeypatch.setenv(name, value)

    with pytest.raises(SettingsError, match=f"{name} must be a positive integer"):
        Settings.from_env()


@pytest.mark.parametrize("overlap", ["invalid", "-1", "800", "900"])
def test_settings_reject_chunk_overlap_outside_chunk_size(
    monkeypatch: pytest.MonkeyPatch, valid_env, overlap: str
):
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("CHUNK_OVERLAP", overlap)

    with pytest.raises(
        SettingsError,
        match="CHUNK_OVERLAP must be at least 0 and less than CHUNK_SIZE",
    ):
        Settings.from_env()


@pytest.mark.parametrize("top_k", ["invalid", "0", "-1"])
def test_pipeline_rejects_invalid_top_k_configuration(
    monkeypatch: pytest.MonkeyPatch,
    valid_env,
    top_k: str,
):
    monkeypatch.setenv("TOP_K", top_k)

    with pytest.raises(SettingsError, match="TOP_K must be a positive integer"):
        Settings.from_env()


def test_app_startup_fails_fast_on_invalid_settings(
    monkeypatch: pytest.MonkeyPatch,
    valid_env,
):
    monkeypatch.delenv("TOP_K")

    with (
        pytest.raises(SettingsError, match="Set TOP_K in the .env file"),
        TestClient(api.app),
    ):
        pass


def test_pipeline_is_built_once_at_startup_and_shared_across_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    valid_env,
):
    (tmp_path / "guide.md").write_text("A document.", encoding="utf-8")
    monkeypatch.setattr(api, "DOCS_DIR", tmp_path)
    # Use the real lifespan settings rather than the conftest override.
    monkeypatch.delitem(api.app.dependency_overrides, api.get_settings)

    builds = []

    def fake_build_pipeline(settings):
        builds.append(settings)
        return RAGPipeline(
            embedder=FakeEmbedder(),
            store=RecordingStore(),
            llm=None,
            top_k=3,
            chunk_size=800,
            chunk_overlap=100,
        )

    monkeypatch.setattr(api, "build_pipeline", fake_build_pipeline)

    with TestClient(api.app) as client:
        assert client.post("/ingest").status_code == 200
        assert client.post("/ingest").status_code == 200

    assert len(builds) == 1
    assert builds[0].top_k == 3


def test_anthropic_llm_reuses_client_across_calls(monkeypatch: pytest.MonkeyPatch):
    created = []
    response = SimpleNamespace(content=[SimpleNamespace(type="text", text="Hi.")])

    def fake_anthropic(api_key):
        created.append(api_key)
        return SimpleNamespace(
            messages=SimpleNamespace(create=lambda **kwargs: response)
        )

    monkeypatch.setattr("src.llm.Anthropic", fake_anthropic)
    llm = AnthropicLLM(model="model-id", api_key="test-key", max_tokens=4096)

    llm.generate(system="System", question="One", documents=[])
    llm.generate(system="System", question="Two", documents=[])

    assert created == ["test-key"]


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2]


class RecordingStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = None
        self.query_text = None
        self.query_k = None
        self.query_embedding = None
        self.query_results = []

    def upsert(self, chunks, embeddings):
        self.chunks = chunks
        self.embeddings = embeddings

    def query(self, text, k, embedding):
        self.query_text = text
        self.query_k = k
        self.query_embedding = embedding
        return self.query_results


class RecordingLLM:
    def __init__(self, answer="A grounded answer.", citations=None):
        self.answer = GeneratedAnswer(text=answer, citations=citations or [])
        self.system = None
        self.question = None
        self.documents = None

    def generate(self, system, question, documents):
        self.system = system
        self.question = question
        self.documents = documents
        return self.answer


class RecordingCollection:
    def __init__(self):
        self.upsert_args = None
        self.query_args = None

    def upsert(self, **kwargs):
        self.upsert_args = kwargs

    def query(self, **kwargs):
        self.query_args = kwargs
        return {
            "documents": [["A document."]],
            "metadatas": [[{"source": "guide.md", "chunk_index": "0"}]],
        }


def test_load_documents_reads_markdown_and_text_recursively(tmp_path: Path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "guide.md").write_text("# Guide", encoding="utf-8")
    (tmp_path / "nested" / "notes.TXT").write_text("Notes", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"not text")

    documents = load_documents(str(tmp_path))

    assert [(document.source, document.text) for document in documents] == [
        ("guide.md", "# Guide"),
        ("nested/notes.TXT", "Notes"),
    ]


def test_load_documents_rejects_missing_directory(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(str(tmp_path / "missing"))


def test_chunk_document_overlaps_adjacent_chunks():
    chunks = chunk_document("guide.md", "abcdefghij", chunk_size=6, overlap=2)

    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]
    assert [chunk.index for chunk in chunks] == [0, 1]


def test_chunk_document_splits_on_headings_with_heading_path_prefix():
    text = (
        "# Guide\n\nIntro text.\n\n"
        "## Install\n\nRun the installer.\n\n"
        "## Usage\n\nCall the API."
    )

    chunks = chunk_document("guide.md", text, chunk_size=800, overlap=100)

    assert [chunk.text for chunk in chunks] == [
        "Guide\n\nIntro text.",
        "Guide > Install\n\nRun the installer.",
        "Guide > Usage\n\nCall the API.",
    ]
    assert [chunk.index for chunk in chunks] == [0, 1, 2]


def test_chunk_document_nests_headings_and_strips_emphasis():
    text = (
        "# **Top**\n"
        "## A\n### A1\n\nDeep text.\n"
        "## __B__ ##\n\nB text.\n"
        "# Other\n\nOther text."
    )

    chunks = chunk_document("guide.md", text, chunk_size=800, overlap=100)

    assert [chunk.text for chunk in chunks] == [
        "Top > A > A1\n\nDeep text.",
        "Top > B\n\nB text.",
        "Other\n\nOther text.",
    ]


def test_chunk_document_ignores_hashes_inside_code_fences():
    text = "# Script\n\n```bash\n# not a heading\necho hi\n```"

    chunks = chunk_document("guide.md", text, chunk_size=800, overlap=100)

    assert [chunk.text for chunk in chunks] == [
        "Script\n\n```bash\n# not a heading\necho hi\n```"
    ]


def test_chunk_document_keeps_preamble_without_prefix():
    chunks = chunk_document(
        "guide.md", "Preamble.\n\n# Heading\n\nBody.", chunk_size=800, overlap=100
    )

    assert [chunk.text for chunk in chunks] == [
        "Preamble.",
        "Heading\n\nBody.",
    ]


def test_chunk_document_splits_long_sections_on_paragraphs_then_characters():
    paragraphs = ["a" * 20, "b" * 20, "c" * 70]
    text = "# H\n\n" + "\n\n".join(paragraphs)

    chunks = chunk_document("guide.md", text, chunk_size=50, overlap=5)

    assert chunks[0].text == "H\n\n" + "a" * 20 + "\n\n" + "b" * 20
    assert all(chunk.text.startswith("H\n\n") for chunk in chunks)
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert "".join(c.text[3:] for c in chunks[1:]).count("c") >= 70


def test_pipeline_ingests_chunks_with_embedder_embeddings(tmp_path: Path):
    (tmp_path / "guide.md").write_text("A document.", encoding="utf-8")
    store = RecordingStore()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=None,
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )

    count = pipeline.ingest(str(tmp_path))

    assert count == 1
    assert store.chunks == [
        Chunk(text="A document.", source="guide.md", index=0, section="")
    ]
    assert store.embeddings == [[0.1, 0.2]]


def test_vector_store_upserts_stable_ids_and_metadata():
    collection = RecordingCollection()
    store = VectorStore(collection)
    chunks = [Chunk(text="A document.", source="guide.md", index=0, section="")]

    store.upsert(chunks, [[0.1, 0.2]])

    assert collection.upsert_args is not None
    assert collection.upsert_args["documents"] == ["A document."]
    assert collection.upsert_args["metadatas"] == [
        {"source": "guide.md", "chunk_index": "0", "section": ""}
    ]
    assert len(collection.upsert_args["ids"][0]) == 64
    assert collection.upsert_args["embeddings"] == [[0.1, 0.2]]


def test_vector_store_queries_with_provided_embedding():
    collection = RecordingCollection()
    store = VectorStore(collection)

    chunks = store.query("What does the document say?", k=3, embedding=[0.1, 0.2])

    assert collection.query_args == {
        "query_embeddings": [[0.1, 0.2]],
        "n_results": 3,
        "include": ["documents", "metadatas"],
    }
    assert chunks == [Chunk(text="A document.", source="guide.md", index=0, section="")]


def test_pipeline_asks_llm_with_top_three_retrieved_chunks():
    store = RecordingStore()
    store.query_results = [
        Chunk(text="Relevant text.", source="guide.md", index=2, section="")
    ]
    llm = RecordingLLM()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=llm,
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )

    result = pipeline.ask("What does the document say?")

    assert result == AskResult(answer="A grounded answer.", citations=[])
    assert store.query_text == "What does the document say?"
    assert store.query_k == 3
    assert store.query_embedding == [0.1, 0.2]
    assert llm.documents == store.query_results
    assert llm.question == "What does the document say?"
    assert "using only the supplied documents" in llm.system


def test_ingest_endpoint_persists_docs_and_returns_chunk_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "guide.md").write_text("A document.", encoding="utf-8")
    store = RecordingStore()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=None,
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setattr(api, "DOCS_DIR", tmp_path)
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ingest")

    assert response.status_code == 200
    assert response.json() == {"chunks_ingested": 1}
    assert store.chunks[0].text == "A document."


def test_ask_endpoint_returns_answer_from_pipeline(
    monkeypatch: pytest.MonkeyPatch,
):
    store = RecordingStore()
    store.query_results = [
        Chunk(text="The answer is 42.", source="guide.md", index=0, section="")
    ]
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=RecordingLLM("The answer is 42."),
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post(
        "/ask", json={"question": "What is the answer?"}
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "The answer is 42.", "citations": []}
    assert store.query_k == 3


def test_ask_endpoint_rejects_toxic_question_without_retrieval_or_generation(
    monkeypatch: pytest.MonkeyPatch,
    toxicity_stub,
):
    toxicity_stub.result = True
    store = RecordingStore()
    llm = RecordingLLM()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=llm,
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ask", json={"question": "toxic text"})

    assert response.status_code == 422
    assert response.json()["detail"] == "Question contains toxic content"
    assert toxicity_stub.calls == [("toxic text", 0.5, "test-toxicity-model")]
    assert store.query_text is None
    assert llm.question is None


def test_ask_endpoint_rejects_question_over_configured_length_before_toxicity(
    monkeypatch: pytest.MonkeyPatch,
    test_settings: Settings,
    toxicity_stub,
):
    short_limit = replace(test_settings, max_question_length=10)
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_settings, lambda: short_limit
    )
    store = RecordingStore()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=RecordingLLM(),
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )
    client = TestClient(api.app)

    too_long = client.post("/ask", json={"question": "x" * 11})
    at_limit = client.post("/ask", json={"question": "x" * 10})

    assert too_long.status_code == 422
    assert too_long.json() == {"detail": "Question must be at most 10 characters"}
    assert at_limit.status_code == 200
    assert toxicity_stub.calls == [("x" * 10, 0.5, "test-toxicity-model")]


def test_ask_endpoint_rejects_empty_question(
    monkeypatch: pytest.MonkeyPatch,
):
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=RecordingStore(),
        llm=RecordingLLM(),
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ask", json={"question": "  "})

    assert response.status_code == 422


def test_ask_endpoint_reports_missing_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
):
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=RecordingStore(),
        llm=AnthropicLLM(model="claude-sonnet-5-5", api_key=None, max_tokens=4096),
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ask", json={"question": "Question?"})

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_ingest_endpoint_returns_not_found_for_missing_docs_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    store = RecordingStore()
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=store,
        llm=None,
        top_k=3,
        chunk_size=800,
        chunk_overlap=100,
    )
    monkeypatch.setattr(api, "DOCS_DIR", tmp_path / "missing")
    monkeypatch.setitem(
        api.app.dependency_overrides, api.get_pipeline, lambda: pipeline
    )

    response = TestClient(api.app).post("/ingest")

    assert response.status_code == 404
    assert "Document directory does not exist" in response.json()["detail"]


def test_openapi_documents_endpoint_status_codes():
    paths = TestClient(api.app).get("/openapi.json").json()["paths"]

    assert set(paths["/ingest"]["post"]["responses"]) == {"200", "404"}
    assert set(paths["/ask"]["post"]["responses"]) == {"200", "422", "503"}
