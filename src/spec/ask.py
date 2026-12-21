from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        # The maximum length comes from MAX_QUESTION_LENGTH and is checked in
        # the endpoint, because a Field limit is fixed at import time.
        description=(
            "Question to answer from the ingested documents, at most "
            "MAX_QUESTION_LENGTH characters"
        ),
        examples=["What does the sample document cover?"],
    )

    @field_validator("question")
    @classmethod
    def strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class Citation(BaseModel):
    id: int = Field(..., description="Number of the matching [n] marker in the answer")
    source: str = Field(
        ..., description="Document path relative to data/docs", examples=["sample.md"]
    )
    section: str = Field(
        ...,
        description="Heading path of the cited chunk; empty if the document has none",
        examples=["Guide > Install"],
    )
    chunk_index: int = Field(..., description="Position of the chunk in its document")
    quote: str = Field(..., description="Exact text quoted from the chunk")


class AskResponse(BaseModel):
    answer: str = Field(
        ...,
        description="Answer generated from the retrieved documents, with [n] "
        "markers pointing to entries in citations",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Sources quoted in the answer, in marker order",
    )
