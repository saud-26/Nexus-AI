"""
NEXUS AI — File Analysis Agent
Handles PDF and DOCX files: extracts text, chunks for embedding, and generates
AI-powered summaries, key topics, and action items via Ollama.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import ollama as ollama_client
from loguru import logger

from backend.config import get_settings
from backend.memory import long_term as ltm

settings = get_settings()

# Chunking parameters
CHUNK_SIZE = 1000       # Characters per chunk
CHUNK_OVERLAP = 100     # Overlap between consecutive chunks


def analyze_file(file_path: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyze a PDF or DOCX file.

    Pipeline:
    1. Extract full text from the document
    2. Split into overlapping chunks
    3. Store chunks in ChromaDB for future retrieval
    4. Generate AI analysis: executive summary, key topics, action items

    Args:
        file_path: Path to the PDF or DOCX file.
        model: Ollama model for text generation.

    Returns:
        Dict with summary, key_topics, action_items, word_count, page_count.
    """
    model = model or settings.MODEL_ANALYSIS
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = path.suffix.lower()
    logger.info(f"File Agent: analyzing {path.name} ({suffix}) with {model}")

    # 1. Extract text
    if suffix == ".pdf":
        text, page_count = _extract_pdf(file_path)
    elif suffix in (".docx", ".doc"):
        text, page_count = _extract_docx(file_path)
    elif suffix in (".xlsx", ".xls"):
        text, page_count = _extract_xlsx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use PDF, DOCX, or XLSX.")

    if not text.strip():
        return {
            "file_path": file_path,
            "filename": path.name,
            "summary": "The document appears to be empty or contains only images.",
            "key_topics": [],
            "action_items": [],
            "word_count": 0,
            "page_count": page_count,
            "chunk_count": 0,
        }

    word_count = len(text.split())

    # 2. Chunk the text
    chunks = _chunk_text(text)
    logger.info(f"Split into {len(chunks)} chunks ({CHUNK_SIZE} chars, {CHUNK_OVERLAP} overlap)")

    # 3. Store in ChromaDB
    for i, chunk in enumerate(chunks):
        ltm.store(
            session_id=f"file_{path.stem}",
            text=chunk,
            metadata={
                "source": path.name,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "type": "document",
            },
        )

    # 4. AI Analysis
    summary, key_topics, action_items = _generate_analysis(text, path.name, model)

    result = {
        "file_path": file_path,
        "filename": path.name,
        "file_type": suffix.lstrip("."),
        "summary": summary,
        "key_topics": key_topics,
        "action_items": action_items,
        "word_count": word_count,
        "page_count": page_count,
        "chunk_count": len(chunks),
    }

    logger.info(f"File analysis complete: {word_count} words, {page_count} pages, {len(chunks)} chunks")
    return result


def _extract_pdf(file_path: str) -> tuple:
    """
    Extract text from a PDF file using pdfplumber (preferred) with PyPDF2 fallback.

    Returns:
        Tuple of (extracted_text, page_count).
    """
    text_parts = []
    page_count = 0

    try:
        import pdfplumber

        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        logger.debug(f"PDF extracted with pdfplumber: {page_count} pages")

    except Exception as exc:
        logger.warning(f"pdfplumber failed ({exc}), trying PyPDF2")
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(file_path)
            page_count = len(reader.pages)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            logger.debug(f"PDF extracted with PyPDF2: {page_count} pages")

        except Exception as exc2:
            logger.error(f"PDF extraction failed entirely: {exc2}")
            return "", 0

    return "\n\n".join(text_parts), page_count


def _extract_docx(file_path: str) -> tuple:
    """
    Extract text from a DOCX file using python-docx.

    Returns:
        Tuple of (extracted_text, page_count_estimate).
    """
    try:
        from docx import Document

        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n\n".join(paragraphs)

        # Rough page estimate (250 words per page)
        word_count = len(text.split())
        page_count = max(1, word_count // 250)

        logger.debug(f"DOCX extracted: {len(paragraphs)} paragraphs, ~{page_count} pages")
        return text, page_count

    except Exception as exc:
        logger.error(f"DOCX extraction failed: {exc}")
        return "", 0


def _extract_xlsx(file_path: str) -> tuple:
    """
    Extract text from an XLSX file using pandas.

    Returns:
        Tuple of (extracted_text, sheet_count_estimate).
    """
    try:
        import pandas as pd

        # Read all sheets into a dictionary of DataFrames
        sheets = pd.read_excel(file_path, sheet_name=None)

        text_parts = []
        for sheet_name, df in sheets.items():
            text_parts.append(f"--- Sheet: {sheet_name} ---")
            # Convert to CSV string, dropping entirely empty rows/cols for cleaner text
            df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
            text_parts.append(df.to_csv(index=False))

        text = "\n\n".join(text_parts)
        sheet_count = len(sheets)

        logger.debug(f"XLSX extracted: {sheet_count} sheets")
        return text, sheet_count

    except Exception as exc:
        logger.error(f"XLSX extraction failed: {exc}")
        return "", 0


def _chunk_text(text: str) -> List[str]:
    """
    Split text into overlapping chunks for embedding.

    Args:
        text: The full document text.

    Returns:
        List of text chunks.
    """
    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]

        # Try to break at a sentence boundary
        if end < len(text):
            last_period = chunk.rfind(".")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > CHUNK_SIZE * 0.5:  # Only break if past halfway
                chunk = chunk[: break_point + 1]
                end = start + break_point + 1

        chunks.append(chunk.strip())
        start = end - CHUNK_OVERLAP  # Overlap

    return [c for c in chunks if c]  # Filter empty chunks


def _generate_analysis(text: str, filename: str, model: str) -> tuple:
    """
    Use Ollama to generate executive summary, key topics, and action items.

    Returns:
        Tuple of (summary, key_topics_list, action_items_list).
    """
    # Truncate text for the LLM context window (keep first ~4000 chars)
    truncated = text[:4000]
    if len(text) > 4000:
        truncated += f"\n\n[... {len(text) - 4000} more characters truncated ...]"

    prompt = f"""You are a professional document analyst. Analyze the following document and provide:

1. An executive summary (3-5 sentences capturing the main points)
2. 5 key topics covered in the document (each as a short phrase)
3. 3 action items or next steps based on the document content

Format your response exactly as:
SUMMARY:
<your executive summary>

KEY TOPICS:
• <topic 1>
• <topic 2>
• <topic 3>
• <topic 4>
• <topic 5>

ACTION ITEMS:
→ <action item 1>
→ <action item 2>
→ <action item 3>

Document filename: {filename}
Document content:
{truncated}"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 1024},
        )
        return _parse_analysis_response(response["message"]["content"])

    except Exception as exc:
        logger.error(f"AI document analysis failed: {exc}")
        return (
            f"Document '{filename}' loaded successfully. AI summary generation failed.",
            ["Document content extracted"],
            ["Review the document manually"],
        )


def _parse_analysis_response(text: str) -> tuple:
    """Parse structured AI response into summary, topics, and actions."""
    summary = ""
    topics: List[str] = []
    actions: List[str] = []

    current_section = None
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue

        if line.upper().startswith("SUMMARY:"):
            current_section = "summary"
            rest = line[8:].strip()
            if rest:
                summary = rest
            continue
        elif line.upper().startswith("KEY TOPICS:"):
            current_section = "topics"
            continue
        elif line.upper().startswith("ACTION ITEMS:"):
            current_section = "actions"
            continue

        if current_section == "summary":
            summary += (" " + line) if summary else line
        elif current_section == "topics" and (line.startswith("•") or line.startswith("-") or line.startswith("*")):
            topics.append(line.lstrip("•-* ").strip())
        elif current_section == "actions" and (line.startswith("→") or line.startswith("-") or line.startswith("*")):
            actions.append(line.lstrip("→-* ").strip())

    if not summary:
        summary = "Document processed successfully."
    if not topics:
        topics = ["Content extracted from document"]
    if not actions:
        actions = ["Review the extracted content"]

    return summary, topics, actions
