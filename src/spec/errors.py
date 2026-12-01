from typing import Any, Dict, List, Union

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Human-readable error message")


class ValidationErrorItem(BaseModel):
    loc: List[Union[str, int]] = Field(..., description="Location of the invalid field")
    msg: str = Field(..., description="What is wrong with the field")
    type: str = Field(..., description="Error type identifier")


class UnprocessableResponse(BaseModel):
    detail: Union[str, List[ValidationErrorItem]] = Field(
        ...,
        description=(
            "A message string when the question is toxic, or a list of field "
            "errors when request validation fails"
        ),
    )


# OpenAPI documentation of every status code each endpoint can return.
INGEST_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    200: {"description": "Documents ingested"},
    404: {"model": ErrorResponse, "description": "Documents directory not found"},
}

ASK_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    200: {"description": "Answer generated"},
    422: {
        "model": UnprocessableResponse,
        "description": (
            "Question is empty, longer than 2000 characters, or contains toxic content"
        ),
    },
    503: {
        "model": ErrorResponse,
        "description": "LLM not configured (missing API key or model)",
    },
}
