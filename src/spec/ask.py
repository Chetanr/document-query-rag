from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to answer from the ingested documents",
        examples=["What does the sample document cover?"],
    )

    @field_validator("question")
    @classmethod
    def strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class AskResponse(BaseModel):
    answer: str = Field(..., description="Answer generated from the retrieved documents")
