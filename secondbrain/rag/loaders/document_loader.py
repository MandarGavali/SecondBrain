"""Validate and read uploaded documents: PDF, DOCX and TXT.

Every loader returns one LangChain Document per page with `page_label`, so answers can cite a page.
PDF pages are the real ones. DOCX pages come from the page breaks Word stored in the file. TXT has no
pages: form feeds are used if present. Without any of these the text is divided into page-sized parts.
"""
import re
import zipfile
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

from secondbrain.config import settings
from secondbrain.core.exceptions import DocumentRejected
from secondbrain.core.logger import get_logger

logger = get_logger("rag.loaders")

SUPPORTED = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT"}
TXT_PAGE_CHARS = 3000
_MAX_UNZIPPED = 200 * 1024 * 1024
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _clean_line(text: str) -> str:
    return " ".join(text.replace("\x00", "").split())


def _pdf_reader(path: Path):
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentRejected("The PDF is password-protected.")
        len(reader.pages)
        return reader
    except DocumentRejected:
        raise
    except Exception as e:
        raise DocumentRejected("The PDF is corrupt or cannot be read.") from e


def _drop_running_lines(pages: list[list[str]]) -> list[list[str]]:
    """Remove headers and footers: a first or last line that repeats on most pages (page numbers ignored)."""
    if len(pages) < 4:
        return pages
    key = lambda line: re.sub(r"\d+", "#", line.lower())
    counts: Counter = Counter()
    for lines in pages:
        counts.update({key(x) for x in lines[:2] + lines[-2:]})
    running = {k for k, n in counts.items() if n >= max(3, 0.6 * len(pages)) and len(k) <= 150}
    out = []
    for lines in pages:
        edge = {0, 1, len(lines) - 1, len(lines) - 2}
        out.append([x for i, x in enumerate(lines) if not (i in edge and key(x) in running)])
    return out


def _read_pdf(path: Path) -> list[tuple[str, str]]:
    reader = _pdf_reader(path)
    labels = reader.page_labels
    raw = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:  # one damaged page must not lose the document
            logger.warning(f"Page {i + 1} could not be extracted: {type(e).__name__}")
            text = ""
        raw.append([line for line in (_clean_line(x) for x in text.split("\n")) if line])
    return [(labels[i] if i < len(labels) else str(i + 1), " ".join(lines))
            for i, lines in enumerate(_drop_running_lines(raw))]


def _read_docx(path: Path) -> list[tuple[str, str]]:
    from docx import Document as Docx

    try:
        with zipfile.ZipFile(path) as z:
            if "word/document.xml" not in z.namelist():
                raise DocumentRejected("The file is not a valid DOCX document.")
            if sum(i.file_size for i in z.infolist()) > _MAX_UNZIPPED:
                raise DocumentRejected("The DOCX expands to an unreasonable size.")
        body = Docx(str(path)).element.body
    except DocumentRejected:
        raise
    except Exception as e:
        raise DocumentRejected("The DOCX is corrupt or cannot be read.") from e

    pages, lines, fresh = [], [], True  # fresh: nothing written since the last explicit page break

    def new_page():
        nonlocal lines
        pages.append("\n".join(x for x in lines if x))
        lines = []

    for para in body.iter(f"{_W}p"):
        text = ""
        for node in para.iter():
            if node.tag == f"{_W}t":
                text += node.text or ""
                fresh = fresh and not (node.text or "").strip()
            elif node.tag in (f"{_W}tab", f"{_W}cr") or (node.tag == f"{_W}br" and node.get(f"{_W}type") != "page"):
                text += " "
            elif node.tag == f"{_W}br" or (node.tag == f"{_W}lastRenderedPageBreak" and not fresh):
                lines.append(_clean_line(text))
                text, fresh = "", True
                new_page()
        lines.append(_clean_line(text))
    new_page()
    if len(pages) == 1:  # Word saved no page breaks in this file
        pages = [p.strip() for p in _page_sized(pages[0])]
    return [(str(i), p) for i, p in enumerate(pages, start=1)]


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    elif b"\x00" in raw:
        raise DocumentRejected("The file is not a plain-text document.")
    else:
        encodings = ("utf-8-sig", "cp1252")
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DocumentRejected("The text encoding of the file is not supported.")


def _page_sized(text: str) -> list[str]:
    """Divide text without page information into parts of about one page, at line ends."""
    parts, current = [], ""
    for line in text.split("\n"):
        if current and len(current) + len(line) > TXT_PAGE_CHARS:
            parts.append(current)
            current = ""
        current += line + "\n"
    return [*parts, current]


def _read_txt(path: Path) -> list[tuple[str, str]]:
    text = _decode(path.read_bytes()).replace("\r\n", "\n")
    if "\f" in text:
        parts = text.split("\f")
    else:
        parts = _page_sized(text)
    clean = lambda p: "\n".join(x for x in (_clean_line(l) for l in p.split("\n")) if x)
    return [(str(i), clean(p)) for i, p in enumerate(parts, start=1)]


_READERS = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt}


def safe_name(filename: str | None) -> str:
    """File name without any directory part or control characters."""
    name = re.split(r"[\\/]", filename or "")[-1]
    return re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip(". ")[-150:]


def validate_file(path: str | Path, name: str | None = None) -> dict:
    """Type, size, page-count and corruption checks. Returns {type, size, pages}; raises DocumentRejected."""
    path = Path(path)
    ext = Path(name or path.name).suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentRejected("Only PDF, DOCX and TXT files are supported.")
    size = path.stat().st_size
    if size == 0:
        raise DocumentRejected("The file is empty.")
    if size > settings.upload_max_mb * 1024 * 1024:
        raise DocumentRejected(f"The file is larger than {settings.upload_max_mb} MB.")
    if ext == ".pdf":
        with open(path, "rb") as fh:
            if b"%PDF-" not in fh.read(1024):
                raise DocumentRejected("The PDF is corrupt or cannot be read.")
        pages = len(_pdf_reader(path).pages)
    else:
        pages = len(_READERS[ext](path))
    if pages > settings.upload_max_pages:
        raise DocumentRejected(f"The document has {pages} pages; the limit is {settings.upload_max_pages}.")
    return {"type": SUPPORTED[ext], "size": size, "pages": pages}


def load_document(path: str | Path, name: str | None = None) -> list[Document]:
    """One Document per non-empty page. Raises DocumentRejected if there is no readable text."""
    path = Path(path)
    name = name or path.name
    pages = _READERS[Path(name).suffix.lower()](path)
    docs = [Document(page_content=text, metadata={"source": name, "document_name": name, "page_label": label,
                                                  "page_index": i})
            for i, (label, text) in enumerate(pages) if text.strip()]
    if not docs:
        raise DocumentRejected("No readable text found. Scanned documents without OCR are not supported.")
    logger.info(f"Loaded {len(docs)} pages with text")
    return docs
