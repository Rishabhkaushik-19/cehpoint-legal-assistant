from pathlib import Path
from app.ingestion.parser import parse_document

corpus_dir = Path("corpus")
for pdf_file in sorted(corpus_dir.glob("*.pdf")):
    doc = parse_document(pdf_file)
    print(f"\n=== {doc.title} ({doc.act_slug}) ===")
    print(f"Total sections parsed: {len(doc.sections)}")
    for s in doc.sections[:4]:
        print(f"  [{s.chapter}] Sec {s.section_num}: {s.heading} ({len(s.body_text)} chars)")