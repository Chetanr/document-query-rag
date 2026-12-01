from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    chunks_ingested: int = Field(
        ..., ge=0, description="Number of document chunks stored in the vector store"
    )
