"""Two-stage V2 trader analyzer: 100% vector-first scoring + selective Top-K LFM3 enrichment."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from .config import ASSET_ALIASES, ASSET_CLASSES, IGNORED_ASSET_NAMES, MONETARY_ZONES, Settings
from .embedder import OllamaEmbedder, SemanticRouter, VectorScoreResult, VectorScorer
from .ingest import build_identity_text, clean_text
from .schemas import (
    AssetImpact,
    AssetSentiment,
    Direction,
    DocumentAnalysis,
    DocumentInput,
    MarketSentimentAggregate,
    ZoneSentiment,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class _LLMAssetItem(BaseModel):
    asset: str
    asset_class: str = "Macro"
    direction: Direction = "neutral"
    conviction: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""


class _LLMExtraction(BaseModel):
    importance_score: float = Field(ge=0.0, le=100.0)
    summary: str
    assets: list[_LLMAssetItem] = Field(default_factory=list)
    monetary_zones: list[str] = Field(default_factory=list)
    overall_sentiment_label: Direction = "neutral"
    overall_sentiment_score: float = Field(default=0.0, ge=-1.0, le=1.0)


def normalize_asset_name(name: str) -> str:
    """Canonicalize asset tickers/pairs and drop publisher/placeholder names."""
    raw = re.sub(r"\s+", " ", (name or "").strip())
    if not raw:
        return ""
    key = raw.lower()
    if key in IGNORED_ASSET_NAMES:
        return ""
    if key in ASSET_ALIASES:
        return ASSET_ALIASES[key]
    # Also check parenthesized ticker like "NVIDIA (NVDA)" -> "NVDA"
    paren = re.search(r"\(([A-Za-z0-9/._-]{2,12})\)", raw)
    if paren:
        cand = paren.group(1).lower()
        if cand in IGNORED_ASSET_NAMES:
            return ""
        if cand in ASSET_ALIASES:
            return ASSET_ALIASES[cand]
    return raw[:40]


def consistent_sentiment_label(score: float, raw_label: Direction) -> Direction:
    """Ensure sentiment label never contradicts the sign of `overall_sentiment_score`."""
    if raw_label == "mixed" and abs(score) < 0.25:
        return "mixed"
    if score >= 0.12:
        return "bullish"
    if score <= -0.12:
        return "bearish"
    return "neutral"


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON safely even if wrapped in `<think>`, markdown fences, or trailing commas."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    start = cleaned.find("{")
    if start != -1:
        cleaned = cleaned[start:]
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object from LLM")
    return obj


def _direction_from_score(score: float, threshold: float = 0.12) -> Direction:
    if score >= threshold:
        return "bullish"
    if score <= -threshold:
        return "bearish"
    return "neutral"


def _prepare_llm_excerpt(doc: DocumentInput) -> str:
    """Format document content cleanly while explicitly marking snippet-only items."""
    identity = build_identity_text(doc, max_chars=1000)
    if doc.content_depth == "snippet_only":
        return (
            f"CONTENT_DEPTH: snippet_only (only title/short snippet available; do NOT invent missing body details)\n"
            f"SOURCE: {doc.source}\n"
            f"TEXT:\n{identity}"
        )

    body_excerpt = clean_text(doc.full_text)[:1600]
    return (
        f"CONTENT_DEPTH: full_text\n"
        f"SOURCE: {doc.source}\n"
        f"HEADER:\n{identity}\n"
        f"BODY_EXCERPT:\n{body_excerpt}"
    )


class TraderAnalyzer:
    """Vector-first scorer + selective Top-K local LFM3 enrichment."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: OllamaEmbedder | None = None,
        router: SemanticRouter | None = None,
        scorer: VectorScorer | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or OllamaEmbedder(self.settings)
        self.router = router or SemanticRouter(
            self.embedder, threshold=self.settings.noise_gate_threshold
        )
        self.scorer = scorer or VectorScorer(
            self.router, supervised_head_path=self.settings.supervised_head_path
        )
        self._client = httpx.Client(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.http_timeout_seconds,
        )

    def _call_lfm3(self, doc: DocumentInput, themes: list[str]) -> _LLMExtraction:
        system_prompt = (
            "You are a senior cross-asset macro & quantitative trading analyst. "
            "Analyze the provided document (paper, central bank note, or market news snippet) "
            "and reply ONLY with a single valid JSON object (no markdown, no prose) matching this structure:\n"
            "{\n"
            '  "importance_score": <float 0-100>,\n'
            '  "summary": "<2-3 concise sentences>",\n'
            '  "monetary_zones": ["<ZONE_CODE>"],\n'
            '  "assets": [{"asset": "<TICKER_OR_PAIR>", "asset_class": "<CLASS>", "direction": "bullish|bearish|neutral|mixed", "conviction": 0.75, "rationale": "<short reason>"}],\n'
            '  "overall_sentiment_label": "bullish|bearish|neutral|mixed",\n'
            '  "overall_sentiment_score": <float -1.0 to 1.0>\n'
            "}\n"
            "Rules:\n"
            "1. importance_score (0-100): 80-100 = market-moving central bank decision, major macro surprise, "
            "or high-alpha quant method; 50-79 = actionable thematic/sector insight; 20-49 = routine commentary; "
            "0-19 = noise.\n"
            "2. summary: 2-3 concise sentences. If CONTENT_DEPTH is snippet_only, explicitly state that only the headline/snippet was available.\n"
            f"3. monetary_zones: choose 1 to 3 relevant codes ONLY from {', '.join(MONETARY_ZONES)}.\n"
            f"4. assets: list 1 to 4 directly impacted assets with asset_class from {', '.join(ASSET_CLASSES)}.\n"
            "5. overall_sentiment_score (-1.0 bearish to +1.0 bullish) must match overall_sentiment_label."
        )
        user_prompt = (
            f"CANDIDATE_THEMES: {', '.join(themes)}\n\n"
            f"{_prepare_llm_excerpt(doc)}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_exc: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            if attempt > 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output was not valid JSON. "
                            "Reply ONLY with valid minified JSON containing keys: "
                            "importance_score, summary, monetary_zones, assets, "
                            "overall_sentiment_label, overall_sentiment_score."
                        ),
                    }
                )
            payload = {
                "model": self.settings.llm_model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 4096,
                    "num_predict": 450,
                    "repeat_penalty": 1.15,
                },
            }
            resp = self._client.post("/api/chat", json=payload, timeout=45.0)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            try:
                parsed = _extract_json_payload(content)
                return _LLMExtraction.model_validate(parsed)
            except Exception as exc:
                last_exc = exc
                messages.append({"role": "assistant", "content": content})

        assert last_exc is not None
        raise last_exc

    def _build_vector_only_analysis(
        self,
        doc: DocumentInput,
        vec_score: VectorScoreResult,
        embed_ms: float,
    ) -> DocumentAnalysis:
        """Build a zero-LLM analysis purely from vector scoring & fast zone cues."""
        if not vec_score.is_financial_relevant:
            return DocumentAnalysis(
                doc_id=doc.id,
                title=doc.title,
                source=doc.source,
                published_date=doc.published_date,
                content_depth=doc.content_depth,
                is_financial_relevant=False,
                semantic_relevance_score=vec_score.semantic_relevance_score,
                importance_score=vec_score.vector_importance_score,
                themes=vec_score.themes,
                summary=(
                    f"Filtered out by Stage 1 semantic noise gate "
                    f"(relevance={vec_score.semantic_relevance_score:.1f}/100)."
                ),
                assets=[],
                monetary_zones=["GLB"],
                overall_sentiment_label="neutral",
                overall_sentiment_score=0.0,
                embed_ms=round(embed_ms, 2),
                llm_ms=0.0,
                skipped_llm=True,
                analysis_tier="noise_filtered",
                existing_impact_score=doc.existing_impact_score,
                existing_sentiment=doc.existing_sentiment,
            )

        excerpt = build_identity_text(doc, max_chars=280)
        return DocumentAnalysis(
            doc_id=doc.id,
            title=doc.title,
            source=doc.source,
            published_date=doc.published_date,
            content_depth=doc.content_depth,
            is_financial_relevant=True,
            semantic_relevance_score=vec_score.semantic_relevance_score,
            importance_score=vec_score.vector_importance_score,
            themes=vec_score.themes,
            summary=f"[Vector-scored] {excerpt}",
            assets=[],
            monetary_zones=vec_score.monetary_zones,
            overall_sentiment_label=vec_score.vector_sentiment_label,
            overall_sentiment_score=vec_score.vector_sentiment_score,
            embed_ms=round(embed_ms, 2),
            llm_ms=0.0,
            skipped_llm=True,
            analysis_tier="vector_only",
            existing_impact_score=doc.existing_impact_score,
            existing_sentiment=doc.existing_sentiment,
        )

    def _enrich_with_lfm3(
        self,
        doc: DocumentInput,
        vec_score: VectorScoreResult,
        embed_ms: float,
    ) -> DocumentAnalysis:
        t1 = time.perf_counter()
        try:
            ext = self._call_lfm3(doc, vec_score.themes)
            llm_ms = (time.perf_counter() - t1) * 1000.0
        except Exception as exc:
            llm_ms = (time.perf_counter() - t1) * 1000.0
            res = self._build_vector_only_analysis(doc, vec_score, embed_ms)
            res.llm_ms = round(llm_ms, 2)
            res.skipped_llm = False
            res.summary = f"LFM3 fallback ({type(exc).__name__}): {build_identity_text(doc, 260)}"
            return res

        zones = [z.upper() for z in ext.monetary_zones if z.upper() in MONETARY_ZONES]
        if not zones:
            zones = vec_score.monetary_zones

        assets = []
        for a in ext.assets[:4]:
            canon = normalize_asset_name(a.asset)
            if not canon:
                continue
            assets.append(
                AssetImpact(
                    asset=canon,
                    asset_class=a.asset_class if a.asset_class in ASSET_CLASSES else "Macro",
                    direction=a.direction,
                    conviction=float(a.conviction),
                    rationale=a.rationale.strip(),
                )
            )

        score = round(float(ext.importance_score), 1)
        sent_score = round(float(ext.overall_sentiment_score), 3)
        sent_label = consistent_sentiment_label(sent_score, ext.overall_sentiment_label)

        return DocumentAnalysis(
            doc_id=doc.id,
            title=doc.title,
            source=doc.source,
            published_date=doc.published_date,
            content_depth=doc.content_depth,
            is_financial_relevant=True,
            semantic_relevance_score=vec_score.semantic_relevance_score,
            importance_score=score,
            themes=vec_score.themes,
            summary=ext.summary.strip(),
            assets=assets,
            monetary_zones=zones,
            overall_sentiment_label=sent_label,
            overall_sentiment_score=sent_score,
            embed_ms=round(embed_ms, 2),
            llm_ms=round(llm_ms, 2),
            skipped_llm=False,
            analysis_tier="lfm3_enriched",
            existing_impact_score=doc.existing_impact_score,
            existing_sentiment=doc.existing_sentiment,
        )

    def analyze_document(self, doc: DocumentInput, use_llm: bool = True) -> DocumentAnalysis:
        """Analyze a single document with VectorScorer and optional LFM3 enrichment."""
        t0 = time.perf_counter()
        identity = build_identity_text(doc)
        vec = self.embedder.embed_one(identity)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        vec_score = self.scorer.score(vec, identity, doc.source, doc.content_depth)

        if not vec_score.is_financial_relevant or not use_llm:
            return self._build_vector_only_analysis(doc, vec_score, embed_ms)
        return self._enrich_with_lfm3(doc, vec_score, embed_ms)

    def analyze_batch(
        self,
        docs: list[DocumentInput],
        selective_llm: bool = True,
        max_llm_calls: int | None = None,
        use_llm: bool | None = None,
    ) -> list[DocumentAnalysis]:
        """Vector-score 100% of docs, and optionally enrich with LFM3 when `use_llm` is enabled."""
        if not docs:
            return []

        identity_texts = [build_identity_text(d) for d in docs]
        t0 = time.perf_counter()
        vecs = self.embedder.embed(identity_texts)
        per_doc_embed_ms = ((time.perf_counter() - t0) * 1000.0) / len(docs)

        scored_items: list[tuple[int, DocumentInput, VectorScoreResult]] = []
        for idx, (doc, text, vec) in enumerate(zip(docs, identity_texts, vecs)):
            vs = self.scorer.score(vec, text, doc.source, doc.content_depth)
            scored_items.append((idx, doc, vs))

        effective_use_llm = (
            self.settings.use_llm_by_default if use_llm is None else use_llm
        )
        if not effective_use_llm or max_llm_calls == 0:
            llm_indices: set[int] = set()
        elif selective_llm:
            candidates = [
                (idx, vs.vector_importance_score)
                for idx, _, vs in scored_items
                if vs.is_financial_relevant
                and vs.vector_importance_score >= self.settings.llm_importance_threshold
            ]
            candidates.sort(key=lambda x: x[1], reverse=True)
            cap = max_llm_calls if max_llm_calls is not None else self.settings.top_k_llm
            chosen = candidates[:cap] if cap is not None else candidates
            llm_indices = {idx for idx, _ in chosen}
        else:
            llm_indices = {
                idx for idx, _, vs in scored_items if vs.is_financial_relevant
            }

        results: list[DocumentAnalysis] = []
        for idx, doc, vs in scored_items:
            if idx in llm_indices:
                results.append(self._enrich_with_lfm3(doc, vs, per_doc_embed_ms))
            else:
                results.append(self._build_vector_only_analysis(doc, vs, per_doc_embed_ms))

        return sorted(results, key=lambda x: x.importance_score, reverse=True)

    def close(self) -> None:
        self._client.close()


def aggregate_market_sentiment(analyses: list[DocumentAnalysis]) -> MarketSentimentAggregate:
    """Aggregate document-level signals into global, zone, and asset sentiment."""
    relevant = [a for a in analyses if a.is_financial_relevant]
    skipped = len(analyses) - len(relevant)

    if not relevant:
        return MarketSentimentAggregate(
            total_docs=len(analyses),
            relevant_docs=0,
            skipped_noise_docs=skipped,
            global_weighted_sentiment=0.0,
            global_label="neutral",
        )

    total_w = sum(max(a.importance_score, 1.0) for a in relevant)
    global_score = (
        sum(max(a.importance_score, 1.0) * a.overall_sentiment_score for a in relevant)
        / total_w
    )

    zone_scores: dict[str, float] = defaultdict(float)
    zone_weights: dict[str, float] = defaultdict(float)
    zone_counts: dict[str, int] = defaultdict(int)

    asset_scores: dict[str, float] = defaultdict(float)
    asset_weights: dict[str, float] = defaultdict(float)
    asset_convs: dict[str, list[float]] = defaultdict(list)
    asset_classes: dict[str, str] = {}

    dir_sign: dict[Literal["bullish", "bearish", "neutral", "mixed"], float] = {
        "bullish": 1.0,
        "bearish": -1.0,
        "neutral": 0.0,
        "mixed": 0.0,
    }

    for doc in relevant:
        w = max(doc.importance_score, 1.0)
        for z in doc.monetary_zones:
            zone_scores[z] += w * doc.overall_sentiment_score
            zone_weights[z] += w
            zone_counts[z] += 1

        for item in doc.assets:
            key = normalize_asset_name(item.asset)
            if not key:
                continue
            asset_classes.setdefault(key, item.asset_class)
            signed = dir_sign[item.direction] * item.conviction
            asset_scores[key] += w * signed
            asset_weights[key] += w
            asset_convs[key].append(item.conviction)

    by_zone = [
        ZoneSentiment(
            zone=z,
            doc_count=zone_counts[z],
            weighted_sentiment=round(zone_scores[z] / zone_weights[z], 3),
            label=_direction_from_score(zone_scores[z] / zone_weights[z]),
            total_weight=round(zone_weights[z], 1),
        )
        for z in sorted(zone_counts, key=lambda k: zone_weights[k], reverse=True)
    ]

    by_asset = []
    for asset_name in sorted(
        asset_scores, key=lambda k: abs(asset_scores[k]), reverse=True
    ):
        ws = asset_scores[asset_name] / asset_weights[asset_name]
        by_asset.append(
            AssetSentiment(
                asset=asset_name,
                asset_class=asset_classes[asset_name],
                mentions=len(asset_convs[asset_name]),
                weighted_score=round(ws, 3),
                direction=_direction_from_score(ws),
                avg_conviction=round(sum(asset_convs[asset_name]) / len(asset_convs[asset_name]), 2),
            )
        )

    return MarketSentimentAggregate(
        total_docs=len(analyses),
        relevant_docs=len(relevant),
        skipped_noise_docs=skipped,
        global_weighted_sentiment=round(global_score, 3),
        global_label=_direction_from_score(global_score),
        by_zone=by_zone,
        by_asset=by_asset,
    )


MarketNewsEngine = TraderAnalyzer
