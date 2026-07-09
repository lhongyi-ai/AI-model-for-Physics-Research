from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - exercised only when pypdf is absent.
    try:
        from PyPDF2 import PdfReader  # type: ignore
    except ImportError:  # pragma: no cover
        PdfReader = None  # type: ignore

from .schema import PaperRecord
from .taxonomy import detect_tags


def slugify(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "paper"


def extract_pdf_text(path: str | Path, max_pages: int | None = None) -> tuple[str, dict]:
    if PdfReader is None:
        return extract_pdf_text_with_pdftotext(path, max_pages=max_pages)
    reader = PdfReader(str(path))
    pages = reader.pages[:max_pages] if max_pages else reader.pages
    chunks: list[str] = []
    for page in pages:
        try:
            chunks.append(page.extract_text() or "")
        except Exception:
            chunks.append("")
    metadata = {str(k).strip("/"): str(v) for k, v in (reader.metadata or {}).items() if v}
    metadata["pages"] = str(len(reader.pages))
    return "\n".join(chunks), metadata


def extract_pdf_text_with_pdftotext(path: str | Path, max_pages: int | None = None) -> tuple[str, dict]:
    executable = shutil.which("pdftotext")
    if not executable:
        raise RuntimeError("PDF ingestion requires pypdf, PyPDF2, or the pdftotext command.")
    command = [executable, "-layout", "-nopgbrk"]
    if max_pages:
        command.extend(["-f", "1", "-l", str(max_pages)])
    command.extend([str(path), "-"])
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    metadata = {"parser": "pdftotext"}
    return result.stdout, metadata


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_title(text: str) -> str:
    text = text.strip().strip(":").strip()
    text = text.replace("∗", "").strip()
    fixes = {
        "T ext": "Text",
        "T EXT": "TEXT",
        "A UTOMATING": "AUTOMATING",
        "MULTI -AGENT": "MULTI-AGENT",
        "AUTOMATING": "Automating",
        "SCIENTIFIC": "Scientific",
        "DISCOVERY": "Discovery",
        "THROUGH": "Through",
    }
    for old, new in fixes.items():
        text = text.replace(old, new)
    return clean_text(text)


def infer_title(path: Path, text: str, metadata: dict) -> str:
    meta_title = clean_title(metadata.get("Title", ""))
    if meta_title and len(meta_title) > 8 and not meta_title.lower().startswith("arxiv"):
        return meta_title[:300]

    raw_lines = [clean_title(line) for line in text[:2500].splitlines()]
    lines = [
        line
        for line in raw_lines
        if len(line) > 6
        and "@" not in line
        and not line.lower().startswith("arxiv")
        and not line.lower().startswith("proceedings")
    ]
    if lines:
        first_line = lines[0]
        if len(lines) > 1 and (
            first_line.upper().startswith("SCIAGENTS")
            or (uppercase_ratio(first_line) > 0.6 and uppercase_ratio(lines[1]) > 0.45)
        ):
            first_line = clean_title(f"{first_line} {lines[1]}")
        if len(first_line) <= 220:
            return first_line[:300]

    first = clean_text(text[:3000])
    abstract_idx = first.lower().find("abstract")
    candidate = first[:abstract_idx] if abstract_idx > 20 else first[:240]
    candidate = re.sub(r"arxiv:\S+", "", candidate, flags=re.I)
    candidate = clean_title(candidate)
    return candidate[:300] if candidate else path.stem


def infer_authors(metadata: dict, text: str) -> list[str]:
    meta_author = clean_text(metadata.get("Author", ""))
    if meta_author:
        return [part.strip() for part in re.split(r";|,", meta_author) if part.strip()][:20]
    return []


def infer_year(path: Path, text: str, metadata: dict) -> int | None:
    arxiv_match = re.match(r"^([0-9]{2})([0-9]{2})\.[0-9]+", path.stem)
    if arxiv_match:
        return 2000 + int(arxiv_match.group(1))
    nature_match = re.search(r"-0?([0-9]{2})-", path.stem)
    if nature_match:
        return 2000 + int(nature_match.group(1))
    candidates = " ".join([path.name, metadata.get("Subject", ""), metadata.get("CreationDate", ""), text[:2000]])
    years = [int(item) for item in re.findall(r"\b(20[0-9]{2})\b", candidates)]
    return min(years) if years else None


def uppercase_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if char.isupper()) / len(letters)


def extract_abstract(text: str) -> str:
    flat = clean_text(text)
    match = re.search(
        r"\bAbstract\b\s*(.*?)(?:\b1\.?\s+Introduction\b|\bI\.?\s+INTRODUCTION\b|\bIntroduction\b)",
        flat,
        flags=re.I,
    )
    if match:
        return clean_text(match.group(1))[:3000]
    return flat[:1200]


def ingest_pdf(path: str | Path, taxonomy: dict, max_pages: int | None = None) -> PaperRecord:
    pdf_path = Path(path)
    text, metadata = extract_pdf_text(pdf_path, max_pages=max_pages)
    title = infer_title(pdf_path, text, metadata)
    abstract = extract_abstract(text)
    clusters, tags, counts = detect_tags(f"{title}\n{abstract}\n{text[:50000]}", taxonomy)

    stem_id = pdf_path.stem
    if re.match(r"^[0-9]{4}\.[0-9]+v?[0-9]*$", stem_id):
        paper_id = stem_id.replace(".", "_")
    else:
        paper_id = slugify(title)[:80]

    return PaperRecord(
        paper_id=paper_id,
        title=title,
        authors=infer_authors(metadata, text),
        year=infer_year(pdf_path, text, metadata),
        source_path=str(pdf_path.resolve()),
        abstract=abstract,
        text_sample=clean_text(text[:12000]),
        clusters=clusters,
        mechanism_tags=tags[:40],
        tag_counts=counts,
        metadata=metadata,
    )


def ingest_directory(pdf_dir: str | Path, taxonomy: dict, max_pages: int | None = None) -> list[PaperRecord]:
    paths = sorted(Path(pdf_dir).glob("*.pdf"))
    return [ingest_pdf(path, taxonomy, max_pages=max_pages) for path in paths]
