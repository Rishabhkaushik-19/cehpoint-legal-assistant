from typing import Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    thread_id: int | None = None
    act_slug_filter: str | None = None


class CitationRef(BaseModel):
    act_slug: str
    act_title: str
    chapter: str
    section_num: str
    heading: str
    snippet: str


class LegalClaim(BaseModel):
    text: str
    section: str
    quote: str


class LLMGroundedOutput(BaseModel):
    status: Literal["answered", "not_found"]
    partial: bool = False
    claims: list[LegalClaim] = Field(default_factory=list)


class ChatResponse(BaseModel):
    status: Literal["answered", "not_found"]
    partial: bool = False
    answer_markdown: str
    claims: list[LegalClaim] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    closest_sections: list[CitationRef] = Field(default_factory=list)
    latency_ms: int
    model_used: str