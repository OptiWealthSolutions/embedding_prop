"""Pydantic schemas for document ingestion, indexing, analysis, and aggregation."""

from typing import Literal
from pydantic import BaseModel, Field


Direction = Literal["bullish", "bearish", "neutral", "mixed"]
ContentDepth = Literal["full_text", "snippet_only"]
ChunkType = Literal["identity", "body"]
AnalysisTier = Literal["vector_only", "lfm3_enriched", "noise_filtered"]
DocKind = Literal["news", "paper"]


class DocumentInput(BaseModel):
    """Normalized representation of a paper, news article, or headline snippet."""

    id: str
    title: str
    source: str
    text_source: Literal["pdf", "html", "abstract", "snippet"] = "abstract"
    abstract: str = ""
    full_text: str = ""
    published_date: str | None = None
    url: str | None = None
    existing_impact_score: float | None = None
    existing_sentiment: str | None = None

    @property
    def content_depth(self) -> ContentDepth:
        """Whether substantial full text is available beyond title + snippet."""
        if self.text_source in ("pdf", "html") and len((self.full_text or "").split()) >= 120:
            return "full_text"
        return "snippet_only"


class TextChunk(BaseModel):
    """Indexed unit of text: either a document-level identity vector or a body chunk."""

    chunk_id: str
    doc_id: str
    chunk_type: ChunkType
    chunk_index: int
    text: str


class AssetImpact(BaseModel):
    """Expected directional impact on a specific traded asset or class."""

    asset: str = Field(description="Ticker, FX pair, index, rate, or commodity (e.g. EUR/USD, US10Y, Gold, SPX)")
    asset_class: str = Field(description="One of FX, Rates/Bonds, Equities, Commodities, Crypto, Volatility, Macro")
    direction: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    rationale: str


class DocumentAnalysis(BaseModel):
    """Structured LLM-ready classification & trading extraction for a document."""

    doc_id: str
    title: str
    source: str
    published_date: str | None = None
    content_depth: ContentDepth
    is_financial_relevant: bool
    semantic_relevance_score: float = Field(ge=0.0, le=100.0)
    importance_score: float = Field(ge=0.0, le=100.0)
    themes: list[str] = Field(default_factory=list)
    summary: str
    assets: list[AssetImpact] = Field(default_factory=list)
    monetary_zones: list[str] = Field(default_factory=list)
    overall_sentiment_label: Direction
    overall_sentiment_score: float = Field(ge=-1.0, le=1.0)
    embed_ms: float = 0.0
    llm_ms: float = 0.0
    skipped_llm: bool = False
    analysis_tier: AnalysisTier = "vector_only"
    existing_impact_score: float | None = None
    existing_sentiment: str | None = None


class ZoneSentiment(BaseModel):
    """Importance-weighted sentiment rollup for one monetary zone."""

    zone: str
    doc_count: int
    weighted_sentiment: float
    label: Direction
    total_weight: float


class AssetSentiment(BaseModel):
    """Importance-weighted directional signal rollup for one asset."""

    asset: str
    asset_class: str
    mentions: int
    weighted_score: float
    direction: Direction
    avg_conviction: float


class MarketSentimentAggregate(BaseModel):
    """Global cross-document trading sentiment overview."""

    total_docs: int
    relevant_docs: int
    skipped_noise_docs: int
    global_weighted_sentiment: float
    global_label: Direction
    by_zone: list[ZoneSentiment] = Field(default_factory=list)
    by_asset: list[AssetSentiment] = Field(default_factory=list)


class StrategyMatch(BaseModel):
    """Alignment between a quantitative paper and a trading strategy family."""

    family: str
    score: float = Field(ge=0.0, le=1.0)


class PaperClassification(BaseModel):
    """Structured strategy & concept taxonomy output for research papers."""

    doc_id: str
    title: str
    source: str
    published_date: str | None = None
    content_depth: ContentDepth
    is_quant_relevant: bool
    relevance_score: float = Field(ge=0.0, le=100.0)
    trading_applicability_score: float = Field(ge=0.0, le=100.0)
    strategy_families: list[StrategyMatch] = Field(default_factory=list)
    quant_concepts: list[str] = Field(default_factory=list)
    methodology_type: str = "unknown"
    research_question: str = ""
    methodology_summary: str = ""
    trading_takeaway: str = ""
    embed_ms: float = 0.0
    llm_ms: float = 0.0
    skipped_llm: bool = True
    analysis_tier: AnalysisTier = "vector_only"


class FamilyRollup(BaseModel):
    """Count & top papers for one strategy family."""

    family: str
    paper_count: int
    avg_applicability: float
    top_titles: list[str] = Field(default_factory=list)


class PaperCorpusSummary(BaseModel):
    """Taxonomy rollup across a corpus of quantitative research papers."""

    total_papers: int
    relevant_papers: int
    skipped_noise_papers: int
    by_family: list[FamilyRollup] = Field(default_factory=list)
    top_concepts: list[tuple[str, int]] = Field(default_factory=list)

