from pydantic import BaseModel, Field


class LegalSection(BaseModel):
    act_slug: str
    chapter: str = "General"
    section_num: str
    heading: str
    body_text: str
    order_index: int


class ParsedActDocument(BaseModel):
    act_slug: str
    title: str
    filename: str
    source_type: str = "pdf"
    sections: list[LegalSection] = Field(default_factory=list)


class SectionChunk(BaseModel):
    chunk_id: str
    act_slug: str
    act_title: str
    chapter: str
    section_num: str
    heading: str
    text: str