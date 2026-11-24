"""embedding_prop: lightweight dual-engine financial embeddings (Market News + Quant Papers)."""

from .analyzer import (
    MarketNewsEngine,
    TraderAnalyzer,
    aggregate_market_sentiment,
    consistent_sentiment_label,
    normalize_asset_name,
)
from .config import Settings
from .embedder import (
    OllamaEmbedder,
    RidgeCalibrationHead,
    SemanticRouter,
    VectorScoreResult,
    VectorScorer,
    dequantize_int8,
    quantize_int8,
)
from .eval import (
    build_v1_vs_v2_comparison,
    compute_retrieval_metrics,
    run_bilingual_retrieval_benchmark,
)
from .index import HybridIndex, SearchResult
from .ingest import (
    build_identity_text,
    chunk_document,
    classify_doc_kind,
    clean_text,
    load_dual_sample_from_research_db,
    load_pdf_file,
    load_recent_from_research_db,
    load_sample_from_research_db,
)
from .llm_format import format_llm_record
from .papers import (
    PaperVectorClassifier,
    QuantPaperEngine,
    summarize_paper_corpus,
)
from .schemas import (
    AssetImpact,
    DocumentAnalysis,
    DocumentInput,
    MarketSentimentAggregate,
    PaperClassification,
    PaperCorpusSummary,
    StrategyMatch,
    TextChunk,
)
from .sentiment import (
    DistributionStats,
    MarketSentimentIndicator,
    SentimentRecord,
    ZoneIndicator,
    compute_market_sentiment_indicator,
)
from .supervised import (
    SupervisedPrediction,
    SupervisedTraderHead,
    build_semantic_features,
)

__all__ = [
    "AssetImpact",
    "DocumentAnalysis",
    "DocumentInput",
    "DistributionStats",
    "HybridIndex",
    "MarketNewsEngine",
    "MarketSentimentAggregate",
    "MarketSentimentIndicator",
    "OllamaEmbedder",
    "PaperClassification",
    "PaperCorpusSummary",
    "PaperVectorClassifier",
    "QuantPaperEngine",
    "RidgeCalibrationHead",
    "SearchResult",
    "SemanticRouter",
    "SentimentRecord",
    "Settings",
    "StrategyMatch",
    "SupervisedPrediction",
    "SupervisedTraderHead",
    "TextChunk",
    "TraderAnalyzer",
    "VectorScoreResult",
    "VectorScorer",
    "ZoneIndicator",
    "aggregate_market_sentiment",
    "build_identity_text",
    "build_semantic_features",
    "build_v1_vs_v2_comparison",
    "chunk_document",
    "classify_doc_kind",
    "clean_text",
    "compute_market_sentiment_indicator",
    "compute_retrieval_metrics",
    "consistent_sentiment_label",
    "dequantize_int8",
    "format_llm_record",
    "load_dual_sample_from_research_db",
    "load_pdf_file",
    "load_recent_from_research_db",
    "load_sample_from_research_db",
    "normalize_asset_name",
    "quantize_int8",
    "run_bilingual_retrieval_benchmark",
    "summarize_paper_corpus",
]
