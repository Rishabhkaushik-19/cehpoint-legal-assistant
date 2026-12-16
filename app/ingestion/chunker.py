import re
import uuid
from app.schemas.document import ParsedActDocument, SectionChunk

MAX_CHUNK_CHARS = 1800
OVERLAP_CHARS = 250

SUBCLAUSE_SPLIT_RE = re.compile(r"(?=\n\s*\((?:\d+|[a-z]{1,2})\)\s+)")


def _split_long_section(body_text: str) -> list[str]:
    if len(body_text) <= MAX_CHUNK_CHARS:
        return [body_text.strip()]

    parts = SUBCLAUSE_SPLIT_RE.split(body_text)
    chunks: list[str] = []
    current = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if len(current) + len(part) + 1 <= MAX_CHUNK_CHARS:
            current = f"{current}\n{part}".strip() if current else part
        else:
            if current:
                chunks.append(current)
            if len(part) <= MAX_CHUNK_CHARS:
                current = part
            else:
                # Hard-wrap oversized single clauses with slight overlap
                start = 0
                while start < len(part):
                    end = start + MAX_CHUNK_CHARS
                    chunks.append(part[start:end].strip())
                    start = end - OVERLAP_CHARS
                current = ""

    if current:
        chunks.append(current)

    return chunks or [body_text.strip()]


def chunk_parsed_document(doc: ParsedActDocument) -> list[SectionChunk]:
    all_chunks: list[SectionChunk] = []

    for section in doc.sections:
        header_prefix = (
            f"[{doc.title} | {section.chapter} | Section {section.section_num}: {section.heading}]\n"
        )
        sub_texts = _split_long_section(section.body_text)

        for idx, sub_text in enumerate(sub_texts):
            raw_key = f"{doc.act_slug}:{section.section_num}:{idx}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_key))
            all_chunks.append(
                SectionChunk(
                    chunk_id=chunk_id,
                    act_slug=doc.act_slug,
                    act_title=doc.title,
                    chapter=section.chapter,
                    section_num=section.section_num,
                    heading=section.heading,
                    text=f"{header_prefix}{sub_text}",
                )
            )

    return all_chunks