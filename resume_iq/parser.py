import io
import fitz
from docx import Document

MAX_FILE_BYTES = 8 * 1024 * 1024

def extract_resume_text(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("File is too large. Maximum supported size is 8 MB.")
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        doc = fitz.open(stream=data, filetype="pdf")
        text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(parts)
    else:
        raise ValueError("Unsupported file format. Upload a PDF or DOCX.")
    return text.strip()
