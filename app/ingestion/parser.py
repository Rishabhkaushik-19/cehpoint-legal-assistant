import re
from pathlib import Path
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.schemas.document import LegalSection, ParsedActDocument

CORPUS_METADATA: dict[str, tuple[str, str]] = {
    "it_act_2000_updated.pdf": ("it-act-2000", "Information Technology Act, 2000"),
    "dpdp_act_2023.pdf": ("dpdp-act-2023", "Digital Personal Data Protection Act, 2023"),
    "intermediary_rules_2021.pdf": (
        "intermediary-rules-2021",
        "IT (Intermediary Guidelines and Digital Media Ethics Code) Rules, 2021",
    ),
    "certin_directions_2022.pdf": (
        "certin-directions-2022",
        "CERT-In Cyber Security Directions, 2022",
    ),
}

NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*THE INFORMATION TECHNOLOGY ACT,\s*2000\s*$", re.I),
    re.compile(r"^\s*THE DIGITAL PERSONAL DATA PROTECTION ACT,\s*2023\s*$", re.I),
    re.compile(r"^\s*\d*\s*THE GAZETTE OF INDIA\s*:?\s*EXTRAORDINARY.*$", re.I),
    re.compile(r"^\s*(?:SEC\.\s*1\]|\[?\s*PART\s+[IVX]+\s*[—–-]\s*(?:SEC|Section)\.?\s*\d+\s*\]?).*$", re.I),
    re.compile(r"^\s*ARRANGEMENT OF SECTIONS\s*$", re.I),
    re.compile(r"^\s*SECTIONS\s*$", re.I),
    re.compile(
        r"^\s*\d+\.\s+(?:Subs|Ins|Omitted|Certain\s+words|The\s+words|Clause|Sub-section|Substituted|Inserted|w\.e\.f|ibid)\b.*",
        re.I,
    ),
]

CHAPTER_RE = re.compile(
    r"^\s*((?:CHAPTER|PART)\s+[IVXLC\d]+(?:\s*[—–-]\s*.+)?)\s*$", re.I
)

SECTION_START_RE = re.compile(
    r"^\s*(?:\d+\[)?(\d+[A-Z]?)\.\s+(?:\(\d+\)\s*)?(.+)$"
)

CERTIN_CLAUSE_RE = re.compile(r"^\s*\(([ivx]+)\)\s*+(.+)", re.I)
ANNEXURE_RE = re.compile(r"^\s*(ANNEXURE\s*[—–-]?\s*[IVX\d]+)\s*$", re.I)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "uploaded-statute"


def extract_raw_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages_text: list[str] = []
        for page in reader.pages:
            raw = (page.extract_text() or "").replace("\xa0", " ")
            cleaned_lines = []
            for line in raw.splitlines():
                if any(pat.match(line) for pat in NOISE_LINE_PATTERNS):
                    continue
                cleaned_lines.append(line.rstrip())
            pages_text.append("\n".join(cleaned_lines))
        return "\n".join(pages_text)

    if suffix in {".html", ".htm"}:
        html = file_path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        return soup.get_text("\n")

    raise ValueError(f"Unsupported file type: {suffix}")


def _skip_front_toc(text: str) -> str:
    front_window = text[:20000]
    matches = list(
        re.finditer(r"(?m)^\s*1\.\s+Short\s+title", front_window, re.I)
    )
    if len(matches) >= 2:
        return text[matches[1].start() :]
    return text


def _extract_clean_heading(raw_rest: str) -> str:
    head = re.split(r"\.[—–-]|\.\s+[—–-]", raw_rest, maxsplit=1)[0]
    head = re.sub(r"\s+", " ", head).strip().rstrip(".,;:")
    if len(head) > 200:
        head = head[:200].rstrip() + "..."
    return head


def _parse_certin_directions(act_slug: str, lines: list[str]) -> list[LegalSection]:
    sections: list[LegalSection] = []
    current_chapter = "Directions under Section 70B(6)"
    current_num: str | None = None
    current_heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if current_num and buffer:
            sections.append(
                LegalSection(
                    act_slug=act_slug,
                    chapter=current_chapter,
                    section_num=current_num,
                    heading=current_heading,
                    body_text="\n".join(buffer).strip(),
                    order_index=len(sections) + 1,
                )
            )

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        ann_match = ANNEXURE_RE.match(stripped)
        if ann_match:
            flush()
            current_chapter = ann_match.group(1).upper()
            current_num = ann_match.group(1).replace(" ", "_")
            current_heading = current_chapter
            buffer = [stripped]
            continue

        clause_match = CERTIN_CLAUSE_RE.match(stripped)
        if clause_match:
            flush()
            roman = clause_match.group(1).lower()
            rest = clause_match.group(2).strip()
            current_num = f"({roman})"
            current_heading = _extract_clean_heading(rest)
            buffer = [stripped]
            continue

        if current_num is None:
            current_num = "Preamble"
            current_heading = "Background and Scope"
        buffer.append(stripped)

    flush()
    return sections


def _parse_standard_statute(act_slug: str, lines: list[str]) -> list[LegalSection]:
    sections: list[LegalSection] = []
    seen_nums: set[str] = set()
    current_chapter = "General"
    next_chapter = "General"
    current_num: str | None = None
    current_heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if current_num and buffer:
            sections.append(
                LegalSection(
                    act_slug=act_slug,
                    chapter=current_chapter,
                    section_num=current_num,
                    heading=current_heading,
                    body_text="\n".join(buffer).strip(),
                    order_index=len(sections) + 1,
                )
            )

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        chap_match = CHAPTER_RE.match(stripped)
        if chap_match:
            next_chapter = re.sub(r"\s+", " ", chap_match.group(1)).strip()
            if not sections:
                if current_num is None:              
                    current_chapter = next_chapter
            continue

        sec_match = SECTION_START_RE.match(stripped)
        if sec_match:
            candidate_num = sec_match.group(1).upper()
            rest_text = sec_match.group(2).strip()

            if re.match(
                r"^(?:Subs|Ins|Omitted|w\.e\.f|ibid|\d+(?:st|nd|rd|th)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\b",
                rest_text,
                re.I,
            ):
                if current_num is not None:
                    buffer.append(stripped)
                continue

            is_valid = False
            if current_num is None:
                is_valid = candidate_num == "1"
            elif candidate_num not in seen_nums:
                prev_digits = int(re.match(r"\d+", current_num).group())
                curr_digits = int(re.match(r"\d+", candidate_num).group())
                has_letter = bool(re.search(r"[A-Z]$", candidate_num))
                if (1 <= curr_digits - prev_digits <= 15) or (
                    curr_digits == prev_digits and has_letter
                ):
                    is_valid = True

            if is_valid:
                flush()
                seen_nums.add(candidate_num)
                current_chapter = next_chapter
                current_num = candidate_num
                current_heading = _extract_clean_heading(rest_text)
                buffer = [stripped]
                continue

        if current_num is not None:
            buffer.append(stripped)

    flush()
    return sections


def parse_document(
    file_path: Path,
    act_slug: str | None = None,
    title: str | None = None,
) -> ParsedActDocument:
    filename = file_path.name
    if filename in CORPUS_METADATA:
        default_slug, default_title = CORPUS_METADATA[filename]
        act_slug = act_slug or default_slug
        title = title or default_title
    else:
        act_slug = act_slug or slugify(file_path.stem)
        title = title or file_path.stem.replace("_", " ").replace("-", " ").title()

    raw_text = extract_raw_text(file_path)
    if act_slug != "certin-directions-2022":
        raw_text = _skip_front_toc(raw_text)

    lines = raw_text.splitlines()
    if act_slug == "certin-directions-2022":
        sections = _parse_certin_directions(act_slug, lines)
    else:
        sections = _parse_standard_statute(act_slug, lines)

    if not sections:
        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
        for idx, para in enumerate(paragraphs[:200], start=1):
            sections.append(
                LegalSection(
                    act_slug=act_slug,
                    chapter="Document Text",
                    section_num=str(idx),
                    heading=para[:75].replace("\n", " "),
                    body_text=para,
                    order_index=idx,
                )
            )

    return ParsedActDocument(
        act_slug=act_slug,
        title=title,
        filename=filename,
        source_type=file_path.suffix.lstrip(".").lower(),
        sections=sections,
    )
