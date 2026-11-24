"""Document ingestion, PDF extraction, identity framing, and chunking."""

from __future__ import annotations

import re
import sqlite3
import uuid
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

from pypdf import PdfReader

from .config import NEWS_SOURCE_PATTERNS, PAPER_SOURCE_PATTERNS, PLACEHOLDER_ABSTRACTS
from .schemas import DocKind, DocumentInput, TextChunk


_BOILERPLATE_RE = re.compile(
    r"(?:INVESTING\.COM RISK WARNING.*?|TRADING COMMODITY FUTURES,\s*OPTIONS.*?)(?:COMPLETE LOSS OF YOUR FUNDS|Trading is not suitable for everyone\.?)",
    re.IGNORECASE,
)


def clean_text(text: str | None) -> str:
    """Collapse excessive whitespace and strip feed risk-warning boilerplate."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    cleaned = _BOILERPLATE_RE.sub("", cleaned).strip()
    cleaned = re.sub(
        r"TRADING COMMODITY FUTURES,\s*OPTIONS,\s*CFD[’']?S\s*SPREAD BETTING AND FOREX\s*INVOLVES\s*HIGH RISKS AND CAN CAUSE YOU A COMPLETE LOSS OF YOUR FUNDS",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned


def _clean_text(text: str | None) -> str:
    return clean_text(text)


def _normalize_abstract(abstract: str | None) -> str:
    """Drop boilerplate placeholder abstracts common in RSS/scraping feeds."""
    cleaned = _clean_text(abstract)
    if cleaned.lower() in PLACEHOLDER_ABSTRACTS:
        return ""
    return cleaned


def build_identity_text(doc: DocumentInput, max_chars: int = 1200) -> str:
    """Build the canonical document-level identity representation.

    Full PDFs and title+snippet news items are both represented via this
    compact identity block so they can be scored and compared fairly.
    """
    title = _clean_text(doc.title)
    abstract = _normalize_abstract(doc.abstract)
    source = _clean_text(doc.source)

    if not abstract and doc.full_text:
        abstract = _clean_text(doc.full_text)[:800]

    parts = [f"[{source}] {title}" if source else title]
    if abstract and abstract.lower() != title.lower():
        parts.append(abstract)

    combined = "\n".join(parts)
    if len(combined) > max_chars:
        combined = combined[: max_chars - 3].rstrip() + "..."
    return combined


def chunk_document(
    doc: DocumentInput,
    chunk_words: int = 350,
    overlap_words: int = 50,
    max_body_chunks: int = 12,
) -> list[TextChunk]:
    """Create a document identity chunk plus optional sliding-window body chunks."""
    identity_text = build_identity_text(doc)
    chunks = [
        TextChunk(
            chunk_id=f"{doc.id}::identity",
            doc_id=doc.id,
            chunk_type="identity",
            chunk_index=0,
            text=identity_text,
        )
    ]

    body = _clean_text(doc.full_text)
    words = body.split()
    if len(words) <= 80:
        return chunks

    step = max(1, chunk_words - overlap_words)
    idx = 0
    for start in range(0, len(words), step):
        if idx >= max_body_chunks:
            break
        window = words[start : start + chunk_words]
        if len(window) < 25 and idx > 0:
            break
        chunks.append(
            TextChunk(
                chunk_id=f"{doc.id}::body::{idx}",
                doc_id=doc.id,
                chunk_type="body",
                chunk_index=idx + 1,
                text=" ".join(window),
            )
        )
        idx += 1
        if start + chunk_words >= len(words):
            break

    return chunks


def load_pdf_file(path: str | Path, source: str = "Local PDF", max_pages: int = 15) -> DocumentInput:
    """Extract text from a local PDF file into a DocumentInput."""
    pdf_path = Path(path)
    reader = PdfReader(str(pdf_path))
    pages_text: list[str] = []
    for page in reader.pages[:max_pages]:
        txt = _clean_text(page.extract_text() or "")
        if txt:
            pages_text.append(txt)

    full_text = "\n".join(pages_text)
    title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()
    abstract = full_text[:800] if full_text else ""
    return DocumentInput(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(pdf_path.resolve()))),
        title=title,
        source=source,
        text_source="pdf",
        abstract=abstract,
        full_text=full_text,
    )


def _row_to_document(row: sqlite3.Row) -> DocumentInput:
    """Convert a SQLite row from Research Platform into DocumentInput."""
    raw_ts = row["text_source"]
    if raw_ts in ("pdf", "html", "abstract"):
        text_source = raw_ts
    else:
        text_source = "snippet"

    pub = row["published_date"]
    pub_str = str(pub)[:19] if pub is not None else None

    return DocumentInput(
        id=str(row["id"]),
        title=str(row["title"] or ""),
        source=str(row["source"] or "Unknown"),
        text_source=text_source,
        abstract=str(row["abstract"] or ""),
        full_text=str(row["full_text"] or ""),
        published_date=pub_str,
        url=row["source_url"] or row["pdf_url"],
        existing_impact_score=row["impact_score"],
        existing_sentiment=row["sentiment_label"],
    )


def _query_bucket(
    cur: sqlite3.Cursor,
    where_sql: str,
    params: Iterable[object],
    limit: int,
    seen_ids: set[str],
) -> list[DocumentInput]:
    sql = f"""
        SELECT id, title, source, text_source, abstract, full_text,
               published_date, source_url, pdf_url, impact_score, sentiment_label
        FROM papers
        WHERE {where_sql}
        ORDER BY published_date DESC
        LIMIT ?
    """
    rows = cur.execute(sql, (*params, limit * 3)).fetchall()
    picked: list[DocumentInput] = []
    for r in rows:
        doc_id = str(r["id"])
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        picked.append(_row_to_document(r))
        if len(picked) >= limit:
            break
    return picked


def load_sample_from_research_db(
    db_path: str | Path,
    limit_per_bucket: int = 3,
) -> list[DocumentInput]:
    """Read a balanced sample of real documents from Research Platform (read-only)."""
    resolved = Path(db_path).resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row

    try:
        cur = conn.cursor()
        seen_ids: set[str] = set()
        docs: list[DocumentInput] = []

        # 1. ING THINK macro/FX notes (exact match; LIKE '%ING%' would match Seeking/Investing)
        docs.extend(
            _query_bucket(
                cur,
                "source = 'ING THINK' AND length(coalesce(title, '')) > 15",
                (),
                limit_per_bucket,
                seen_ids,
            )
        )
        # 2. Investing.com snippet-only news
        docs.extend(
            _query_bucket(
                cur,
                "source LIKE 'Investing%' AND length(coalesce(full_text, '')) = 0",
                (),
                limit_per_bucket,
                seen_ids,
            )
        )
        # 3. Full PDFs (quant/central bank/academic papers)
        docs.extend(
            _query_bucket(
                cur,
                "text_source = 'pdf' AND length(coalesce(full_text, '')) > 2000",
                (),
                limit_per_bucket,
                seen_ids,
            )
        )
        # 4. Macro / Central bank / Markets HTML or detailed abstract
        docs.extend(
            _query_bucket(
                cur,
                "(source LIKE 'Bloomberg%' OR source LIKE 'FXStreet%' OR source LIKE 'BIS%' OR source LIKE 'ECB%') "
                "AND length(coalesce(abstract, '') || coalesce(full_text, '')) > 150",
                (),
                limit_per_bucket,
                seen_ids,
            )
        )
        # 5. Off-topic SSRN noise to verify the semantic noise gate
        noise_docs = _query_bucket(
            cur,
            "source LIKE '%SSRN%' AND ("
            "lower(title) LIKE '%wildlife%' OR lower(title) LIKE '%biopsy%' "
            "OR lower(title) LIKE '%clinical%' OR lower(title) LIKE '%parliamentary%' "
            "OR lower(title) LIKE '%neck%' OR lower(title) LIKE '%cancer%'"
            ")",
            (),
            max(2, limit_per_bucket - 1),
            seen_ids,
        )
        docs.extend(noise_docs)
        return docs
    finally:
        conn.close()


def load_recent_from_research_db(
    db_path: str | Path,
    limit: int = 50,
) -> list[DocumentInput]:
    """Load the latest `limit` diverse documents from Research Platform (read-only).

    Ensures the batch includes recent items across feeds plus a few full PDFs,
    ING THINK notes, Investing.com snippets, and SSRN off-topic rows if missing
    from the very newest slice.
    """
    resolved = Path(db_path).resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row

    try:
        cur = conn.cursor()
        seen_ids: set[str] = set()
        docs: list[DocumentInput] = []

        # Seed with a couple of ING THINK, full PDFs, and SSRN noise so every type is tested.
        docs.extend(
            _query_bucket(
                cur,
                "source = 'ING THINK' AND length(coalesce(title, '')) > 15",
                (),
                2,
                seen_ids,
            )
        )
        docs.extend(
            _query_bucket(
                cur,
                "text_source = 'pdf' AND length(coalesce(full_text, '')) > 2000",
                (),
                3,
                seen_ids,
            )
        )
        docs.extend(
            _query_bucket(
                cur,
                "source LIKE '%SSRN%' AND ("
                "lower(title) LIKE '%wildlife%' OR lower(title) LIKE '%biopsy%' "
                "OR lower(title) LIKE '%clinical%' OR lower(title) LIKE '%neck%' OR lower(title) LIKE '%cancer%'"
                ")",
                (),
                2,
                seen_ids,
            )
        )

        remaining = max(0, limit - len(docs))
        if remaining > 0:
            docs.extend(
                _query_bucket(
                    cur,
                    "length(coalesce(title, '')) > 15",
                    (),
                    remaining,
                    seen_ids,
                )
            )
        return docs[:limit]
    finally:
        conn.close()


_ACADEMIC_TITLE_RE = re.compile(
    r"\b(?:working paper|evidence from|estimation of|stochastic|predictive densit|portfolio optimization|"
    r"empirical analysis|equilibrium|fractional|volatility model|cointegration|bayesian)\b",
    re.IGNORECASE,
)


def classify_doc_kind(doc: DocumentInput) -> DocKind:
    """Route a document to 'news' (articles/desk notes) or 'paper' (research).

    Avoids using `text_source == 'pdf'` because Investing.com and FXStreet
    also store full text extracted from PDFs.
    """
    src = (doc.source or "").lower()
    if any(pat in src for pat in PAPER_SOURCE_PATTERNS):
        return "paper"
    if any(pat in src for pat in NEWS_SOURCE_PATTERNS):
        return "news"
    if _ACADEMIC_TITLE_RE.search(doc.title or ""):
        return "paper"
    return "news"


def load_dual_sample_from_research_db(
    db_path: str | Path,
    news_limit: int = 25,
    papers_limit: int = 25,
) -> tuple[list[DocumentInput], list[DocumentInput]]:
    """Load distinct balanced samples of market news and research papers (read-only)."""
    resolved = Path(db_path).resolve()
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row

    try:
        cur = conn.cursor()
        seen_news: set[str] = set()
        news_docs: list[DocumentInput] = []

        news_docs.extend(
            _query_bucket(
                cur,
                "source = 'ING THINK' AND length(coalesce(title, '')) > 15",
                (),
                min(4, news_limit),
                seen_news,
            )
        )
        news_docs.extend(
            _query_bucket(
                cur,
                "source LIKE 'Investing%' AND length(coalesce(title, '')) > 15",
                (),
                min(6, news_limit),
                seen_news,
            )
        )
        rem_news = max(0, news_limit - len(news_docs))
        if rem_news > 0:
            news_docs.extend(
                _query_bucket(
                    cur,
                    "(source LIKE 'Bloomberg%' OR source LIKE 'FXStreet%' OR source LIKE 'Seeking Alpha%' "
                    "OR source LIKE 'Financial Times%' OR source LIKE 'CNBC%' OR source = 'ING THINK' "
                    "OR source LIKE 'Investing%') AND length(coalesce(title, '')) > 15",
                    (),
                    rem_news,
                    seen_news,
                )
            )

        seen_papers: set[str] = set()
        paper_docs: list[DocumentInput] = []
        # Include real quant/econ/central bank research + 2 off-topic SSRN noise papers
        paper_docs.extend(
            _query_bucket(
                cur,
                "source LIKE '%SSRN%' AND ("
                "lower(title) LIKE '%wildlife%' OR lower(title) LIKE '%biopsy%' "
                "OR lower(title) LIKE '%cancer%' OR lower(title) LIKE '%neck%'"
                ")",
                (),
                min(2, papers_limit),
                seen_papers,
            )
        )
        paper_docs.extend(
            _query_bucket(
                cur,
                "(source IN ('BIS Hub', 'BIS WP', 'ECB Research', 'NBER', 'Amundi Research', 'Monetary (NEP)') "
                "OR source LIKE '%SSRN%' OR lower(source) LIKE '%arxiv%') "
                "AND length(coalesce(title, '')) > 15",
                (),
                max(0, papers_limit - len(paper_docs)),
                seen_papers,
            )
        )
        return news_docs[:news_limit], paper_docs[:papers_limit]
    finally:
        conn.close()
