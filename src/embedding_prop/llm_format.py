"""Token-efficient, zero-bloat JSON formatting optimized for downstream LLM report writers."""

from __future__ import annotations

from typing import Any

from .schemas import DocumentAnalysis, PaperClassification


def _drop_empty(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v not in (None, "", [], {})}


def _ref_of(doc_id: str) -> str:
    clean = (doc_id or "").replace("-", "")
    return f"RP-{clean[:8]}" if clean else "RP-unknown"


def _normalize_dir(val: str | None) -> str:
    low = (val or "neutral").lower()
    if low == "positive":
        return "bullish"
    if low == "negative":
        return "bearish"
    return low


def format_llm_record(
    item: DocumentAnalysis | PaperClassification | dict[str, Any],
    *,
    available_at: str | None = None,
    url: str | None = None,
    ref: str | None = None,
    excerpt: str | None = None,
) -> dict[str, Any]:
    """Convert any analysis object or DB row into compact, LLM-ready JSON."""
    if isinstance(item, DocumentAnalysis):
        record: dict[str, Any] = {
            "ref": ref or _ref_of(item.doc_id),
            "doc_id": item.doc_id,
            "doc_kind": "news",
            "title": item.title,
            "source": item.source,
            "published_at": item.published_date,
            "available_at": available_at or item.published_date,
            "evidence": item.content_depth,
            "importance_0_100": round(item.importance_score, 1),
            "tier": item.analysis_tier,
            "url": url,
            "signal": _drop_empty(
                {
                    "dir": item.overall_sentiment_label,
                    "score": round(item.overall_sentiment_score, 3),
                    "zones": item.monetary_zones,
                    "themes": item.themes,
                    "assets": [
                        _drop_empty(
                            {
                                "t": a.asset,
                                "cls": a.asset_class,
                                "dir": a.direction,
                                "conv": round(a.conviction, 2),
                                "why": a.rationale,
                            }
                        )
                        for a in item.assets
                    ],
                }
            ),
            "summary": item.summary,
        }
        if item.content_depth == "snippet_only":
            record["warning"] = (
                "Only headline/short snippet available; do NOT infer unseen figures or full-article claims."
            )
        return _drop_empty(record)

    if isinstance(item, PaperClassification):
        record = {
            "ref": ref or _ref_of(item.doc_id),
            "doc_id": item.doc_id,
            "doc_kind": "paper",
            "title": item.title,
            "source": item.source,
            "published_at": item.published_date,
            "available_at": available_at or item.published_date,
            "evidence": item.content_depth,
            "importance_0_100": round(item.trading_applicability_score, 1),
            "tier": item.analysis_tier,
            "url": url,
            "quant": _drop_empty(
                {
                    "applicability_0_100": round(item.trading_applicability_score, 1),
                    "families": [
                        {"family": f.family, "score": round(f.score, 3)}
                        for f in item.strategy_families
                    ],
                    "concepts": item.quant_concepts,
                    "method": item.methodology_type,
                    "question": item.research_question,
                    "methodology": item.methodology_summary,
                    "takeaway": item.trading_takeaway,
                }
            ),
        }
        if item.content_depth == "snippet_only":
            record["warning"] = (
                "Only abstract/snippet available; do NOT fabricate sample sizes or backtest statistics."
            )
        return _drop_empty(record)

    # Generic dict / ORM projection from Research Platform
    doc_id = str(item.get("id") or item.get("doc_id") or "")
    kind = item.get("doc_kind") or "news"
    evidence = item.get("content_depth") or (
        "full_text" if item.get("text_source") in ("pdf", "html") else "snippet_only"
    )
    record = {
        "ref": ref or item.get("ref") or _ref_of(doc_id),
        "doc_id": doc_id,
        "doc_kind": kind,
        "title": item.get("title"),
        "source": item.get("source"),
        "published_at": item.get("published_date"),
        "available_at": available_at or item.get("available_at") or item.get("published_date"),
        "evidence": evidence,
        "importance_0_100": round(float(item["impact_score"]), 1)
        if item.get("impact_score") is not None
        else None,
        "tier": item.get("analysis_tier"),
        "url": url or item.get("source_url") or item.get("pdf_url"),
    }
    if evidence == "snippet_only":
        record["warning"] = (
            "Only headline/abstract available; do NOT fabricate unseen full-text details."
        )

    if kind == "paper":
        q_tax = item.get("quant_taxonomy") or {}
        record["quant"] = _drop_empty(
            {
                "applicability_0_100": q_tax.get("trading_applicability_score")
                or record.get("importance_0_100"),
                "families": q_tax.get("strategy_families") or [],
                "concepts": q_tax.get("quant_concepts") or [],
                "method": q_tax.get("methodology_type"),
                "question": q_tax.get("research_question"),
                "methodology": q_tax.get("methodology_summary"),
                "takeaway": q_tax.get("trading_takeaway") or item.get("summary"),
            }
        )
    else:
        raw_assets = item.get("asset_impacts") or []
        compact_assets = [
            _drop_empty(
                {
                    "t": a.get("asset") or a.get("t"),
                    "cls": a.get("asset_class") or a.get("cls"),
                    "dir": a.get("direction") or a.get("dir"),
                    "conv": a.get("conviction") if a.get("conviction") is not None else a.get("conv"),
                    "why": a.get("rationale") or a.get("why"),
                }
            )
            for a in raw_assets
            if isinstance(a, dict)
        ]
        record["signal"] = _drop_empty(
            {
                "dir": _normalize_dir(item.get("sentiment_label")),
                "score": round(float(item["sentiment_score"]), 3)
                if item.get("sentiment_score") is not None
                else None,
                "zones": item.get("area") or item.get("monetary_zones") or [],
                "pairs": item.get("currency_pairs") or [],
                "assets": compact_assets,
            }
        )
        record["summary"] = excerpt or item.get("summary") or item.get("abstract")

    return _drop_empty(record)
