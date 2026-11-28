import io
from docx import Document


def text_to_docx_bytes(title: str, body: str) -> bytes:
    doc = Document()
    doc.add_heading(title, level=1)
    for line in body.splitlines():
        cleaned = line.strip()
        if cleaned:
            doc.add_paragraph(cleaned)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()
