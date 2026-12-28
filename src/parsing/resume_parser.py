"""Resume parsing module supporting PDF, DOCX, and TXT files.

Design principles:
- Extracts text without altering meaning or fabricating missing details.
- Reuses ``src.data.preprocess.clean_text`` for optional normalization while
  always preserving ``raw_text`` separately.
- Handles missing, invalid, empty, corrupted, and unsupported files safely with
  explicit exception types and a non-raising ``safe_parse_resume()`` wrapper.
- Prefers ``pypdf`` / ``python-docx`` when installed and provides safe stdlib
  fallbacks for DOCX (OOXML via ``zipfile`` + ``ElementTree``) and simple
  unencrypted PDF text streams (``zlib`` + ``Tj``/``TJ`` operators).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib

from src.data.preprocess import clean_text

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")

# WordprocessingML XML namespace
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Regex helpers for minimal stdlib PDF text-stream fallback
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_BT_ET_RE = re.compile(rb"BT\b(.*?)ET\b", re.DOTALL)
_PDF_TJ_STR_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)\s*Tj")
_PDF_TJ_ARR_RE = re.compile(rb"\[((?:[^\[\]]|\((?:\\.|[^\\()])*\))*)\]\s*TJ")
_PDF_ARR_TOKEN_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)|(-?\d+(?:\.\d+)?)")
_PDF_OCTAL_ESC_RE = re.compile(rb"\\([0-7]{1,3})")


class ResumeParseError(ValueError):
    """Base error raised when a resume file cannot be parsed safely."""


class UnsupportedFileTypeError(ResumeParseError):
    """Raised when the resume extension is not in PDF, DOCX, or TXT."""


class EmptyResumeError(ResumeParseError):
    """Raised when a file is empty or yields no extractable text."""


class CorruptedFileError(ResumeParseError):
    """Raised when a file is malformed, truncated, encrypted, or unreadable."""


@dataclass
class ParseResult:
    """Structured result returned by ``safe_parse_resume`` / ``safe_parse_resume_bytes``."""

    ok: bool
    text: str = ""
    raw_text: str = ""
    file_type: str = ""
    backend: str = ""
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def _decode_txt_bytes(data: bytes) -> tuple[str, str]:
    """Decode plain-text resume bytes safely using common encodings."""
    if b"\x00" in data[:1024] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise CorruptedFileError("TXT file appears to contain binary NUL bytes.")

    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise CorruptedFileError("Unable to decode TXT file with supported encodings.")


def _extract_docx_with_python_docx(data: bytes) -> str:
    import docx  # type: ignore

    document = docx.Document(io.BytesIO(data))
    parts: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))
    return "\n".join(parts)


def _extract_docx_stdlib(data: bytes) -> str:
    """Read paragraphs and table rows directly from ``word/document.xml`` in memory."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise CorruptedFileError("DOCX file is not a valid ZIP/OOXML archive.") from exc

    with zf:
        if "word/document.xml" not in zf.namelist():
            raise CorruptedFileError("DOCX archive is missing required 'word/document.xml'.")
        try:
            xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
        except (zipfile.BadZipFile, KeyError, RuntimeError, ET.ParseError) as exc:
            raise CorruptedFileError(f"DOCX XML content is corrupted: {exc}") from exc

    parts: list[str] = []
    body = root.find(f"{_W_NS}body")
    container = body if body is not None else root

    for elem in container:
        if elem.tag == f"{_W_NS}p":
            text = "".join(t.text for t in elem.iter(f"{_W_NS}t") if t.text)
            if text.strip():
                parts.append(text)
        elif elem.tag == f"{_W_NS}tbl":
            for tr in elem.findall(f"{_W_NS}tr"):
                cells_txt: list[str] = []
                for tc in tr.findall(f"{_W_NS}tc"):
                    cell_paras = [
                        "".join(t.text for t in p.iter(f"{_W_NS}t") if t.text).strip()
                        for p in tc.findall(f"{_W_NS}p")
                    ]
                    cell_joined = " ".join(p for p in cell_paras if p)
                    if cell_joined:
                        cells_txt.append(cell_joined)
                if cells_txt:
                    parts.append(" | ".join(cells_txt))

    return "\n".join(parts)


def _extract_docx_bytes(data: bytes) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    try:
        import docx  # noqa: F401
    except ImportError:
        text = _extract_docx_stdlib(data)
        warnings.append("Extracted DOCX via stdlib OOXML parser (install `python-docx` for full fidelity).")
        return text, "stdlib_ooxml", warnings

    try:
        return _extract_docx_with_python_docx(data), "python-docx", warnings
    except Exception as primary_exc:
        # Fall back to stdlib OOXML reader for valid minimal DOCX packages (e.g., missing _rels/.rels)
        # while still rejecting corrupted ZIPs, missing word/document.xml, or invalid XML.
        try:
            text = _extract_docx_stdlib(data)
        except CorruptedFileError:
            raise CorruptedFileError(f"Failed to parse DOCX file: {primary_exc}") from primary_exc
        warnings.append(
            f"python-docx could not parse DOCX ({primary_exc}); extracted via stdlib OOXML fallback."
        )
        return text, "stdlib_ooxml", warnings


def _unescape_pdf_literal(raw: bytes) -> str:
    """Decode standard PDF literal string escapes into Unicode text."""
    # Octal escapes first
    def _oct(match: re.Match[bytes]) -> bytes:
        return bytes([int(match.group(1), 8) & 0xFF])

    out = _PDF_OCTAL_ESC_RE.sub(_oct, raw)
    replacements = [
        (b"\\n", b"\n"),
        (b"\\r", b"\r"),
        (b"\\t", b"\t"),
        (b"\\b", b"\b"),
        (b"\\f", b"\f"),
        (b"\\(", b"("),
        (b"\\)", b")"),
        (b"\\\\", b"\\"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="replace")


def _extract_pdf_stdlib(data: bytes) -> str:
    """Minimal pure-stdlib PDF text extractor for unencrypted simple PDF streams."""
    if b"%PDF-" not in data[:1024]:
        raise CorruptedFileError("PDF file is missing a valid '%PDF-' header.")
    if b"/Encrypt" in data:
        raise CorruptedFileError("Encrypted PDF files are not supported without pypdf and credentials.")
    if b"endobj" not in data and b"stream" not in data:
        raise CorruptedFileError("PDF file appears truncated or malformed.")

    chunks: list[str] = []
    for match in _PDF_STREAM_RE.finditer(data):
        raw_stream = match.group(1)
        stream_data = raw_stream
        # Attempt zlib decompression if compressed with FlateDecode
        if b"BT" not in raw_stream:
            try:
                stream_data = zlib.decompress(raw_stream.strip(b"\r\n"))
            except zlib.error:
                continue

        if b"BT" not in stream_data:
            continue

        for block in _PDF_BT_ET_RE.finditer(stream_data):
            body = block.group(1)
            for tj in _PDF_TJ_STR_RE.finditer(body):
                decoded = _unescape_pdf_literal(tj.group(1))
                if decoded:
                    chunks.append(decoded)
            for tj_arr in _PDF_TJ_ARR_RE.finditer(body):
                arr_parts: list[str] = []
                for tok in _PDF_ARR_TOKEN_RE.finditer(tj_arr.group(1)):
                    if tok.group(1) is not None:
                        arr_parts.append(_unescape_pdf_literal(tok.group(1)))
                    elif tok.group(2) is not None and float(tok.group(2)) <= -120:
                        arr_parts.append(" ")
                joined = "".join(arr_parts)
                if joined:
                    chunks.append(joined)
            if chunks and not chunks[-1].endswith("\n"):
                chunks.append("\n")

    return "".join(chunks)


def _extract_pdf_bytes(data: bytes) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    primary_exc: Exception | None = None
    primary_name: str = ""

    # 1. Prefer pypdf if installed
    try:
        from pypdf import PdfReader  # type: ignore

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise CorruptedFileError("Encrypted PDF files are not supported.")
            pages_text = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages_text), "pypdf", warnings
        except ResumeParseError:
            raise
        except Exception as exc:
            primary_exc = exc
            primary_name = "pypdf"
    except ImportError:
        pass

    # 2. Fallback to pdfplumber if installed (only when pypdf was not installed)
    if primary_exc is None:
        try:
            import pdfplumber  # type: ignore

            try:
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    pages_text = [page.extract_text() or "" for page in pdf.pages]
                return "\n".join(pages_text), "pdfplumber", warnings
            except Exception as exc:
                primary_exc = exc
                primary_name = "pdfplumber"
        except ImportError:
            pass

    # 3. Minimal stdlib fallback (handles simple unencrypted Tj/TJ & FlateDecode PDFs).
    # Genuinely corrupted (bad header, truncated) or encrypted PDFs still raise CorruptedFileError.
    try:
        text = _extract_pdf_stdlib(data)
    except CorruptedFileError:
        if primary_exc is not None:
            raise CorruptedFileError(f"Failed to parse PDF file with {primary_name}: {primary_exc}") from primary_exc
        raise

    if primary_exc is not None:
        # Avoid silently turning a malformed non-text PDF into an empty-resume error
        if not text.strip() and b"BT" not in data and b"/FlateDecode" not in data:
            raise CorruptedFileError(f"Failed to parse PDF file with {primary_name}: {primary_exc}") from primary_exc
        warnings.append(
            f"{primary_name} could not parse PDF ({primary_exc}); extracted via stdlib fallback."
        )
    else:
        warnings.append(
            "Extracted PDF via stdlib fallback (install `pypdf` for full CMap, multi-column, and complex PDF support)."
        )
    return text, "stdlib_pdf", warnings


def _finalize_text(raw_text: str, *, clean: bool, remove_urls: bool) -> str:
    if not raw_text or not raw_text.strip():
        raise EmptyResumeError("Resume file contains no extractable text.")

    if not clean:
        return raw_text.strip()

    cleaned = clean_text(raw_text, remove_urls=remove_urls)
    if cleaned is None or not str(cleaned).strip():
        raise EmptyResumeError("Resume text is empty after cleaning.")
    return str(cleaned)


def _normalize_extension(filename_or_path: str | Path) -> str:
    ext = Path(filename_or_path).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported resume file type '{ext or '<none>'}'. "
            f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    return ext


def parse_resume_bytes(
    data: bytes,
    filename: str,
    *,
    clean: bool = True,
    remove_urls: bool = False,
) -> ParseResult:
    """Parse resume bytes given a filename/extension without fabricating missing content.

    ``remove_urls=False`` by default preserves candidate portfolio/GitHub/LinkedIn links
    while cleaning encoding artifacts, HTML, control characters, and stray whitespace.
    """
    ext = _normalize_extension(filename)
    if not data:
        raise EmptyResumeError(f"Resume file '{filename}' is empty (0 bytes).")

    if ext == ".txt":
        raw_text, enc = _decode_txt_bytes(data)
        backend = f"txt:{enc}"
        warnings: list[str] = []
    elif ext == ".docx":
        raw_text, backend, warnings = _extract_docx_bytes(data)
    else:  # .pdf
        raw_text, backend, warnings = _extract_pdf_bytes(data)

    final_text = _finalize_text(raw_text, clean=clean, remove_urls=remove_urls)
    return ParseResult(
        ok=True,
        text=final_text,
        raw_text=raw_text.strip(),
        file_type=ext.lstrip("."),
        backend=backend,
        warnings=warnings,
    )


def parse_resume(
    path: str | Path,
    *,
    clean: bool = True,
    remove_urls: bool = False,
) -> ParseResult:
    """Parse a resume from disk (PDF, DOCX, or TXT)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    if not file_path.is_file():
        raise ResumeParseError(f"Resume path is not a file: {file_path}")

    # Validate extension before reading bytes
    _normalize_extension(file_path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise CorruptedFileError(f"Could not read resume file '{file_path}': {exc}") from exc

    return parse_resume_bytes(data, file_path.name, clean=clean, remove_urls=remove_urls)


def safe_parse_resume(
    path: str | Path,
    *,
    clean: bool = True,
    remove_urls: bool = False,
) -> ParseResult:
    """Non-raising wrapper around ``parse_resume`` for UI and batch callers."""
    try:
        return parse_resume(path, clean=clean, remove_urls=remove_urls)
    except (FileNotFoundError, ResumeParseError) as exc:
        return ParseResult(
            ok=False,
            file_type=Path(path).suffix.lower().lstrip("."),
            error=str(exc),
        )


def safe_parse_resume_bytes(
    data: bytes,
    filename: str,
    *,
    clean: bool = True,
    remove_urls: bool = False,
) -> ParseResult:
    """Non-raising wrapper around ``parse_resume_bytes`` for uploaded files."""
    try:
        return parse_resume_bytes(data, filename, clean=clean, remove_urls=remove_urls)
    except ResumeParseError as exc:
        return ParseResult(
            ok=False,
            file_type=Path(filename).suffix.lower().lstrip("."),
            error=str(exc),
        )


def extract_resume_text(path: str | Path, *, clean: bool = True, remove_urls: bool = False) -> str:
    """Convenience helper returning only the extracted resume text string."""
    return parse_resume(path, clean=clean, remove_urls=remove_urls).text

