"""Configuration settings and domain constants for embedding_prop V2."""

import os
from pathlib import Path
from pydantic import BaseModel, Field

DEFAULT_SUPERVISED_HEAD_PATH = str(
    Path(__file__).resolve().parents[2] / "models" / "supervised_trader_v1.npz"
)

MONETARY_ZONES: tuple[str, ...] = (
    "USD",
    "EUR",
    "GBP",
    "JPY",
    "CHF",
    "CAD",
    "AUD",
    "NZD",
    "CNY",
    "GLB",
)

ASSET_CLASSES: tuple[str, ...] = (
    "FX",
    "Rates/Bonds",
    "Equities",
    "Commodities",
    "Crypto",
    "Volatility",
    "Macro",
)

PLACEHOLDER_ABSTRACTS: frozenset[str] = frozenset(
    {
        "click link for abstract.",
        "click link for abstract",
        "no abstract available.",
        "no abstract available",
        "untitled",
        "",
    }
)

# Institutional signal weighting (market relevance bonus for vector-first scoring).
SOURCE_TIERS: dict[str, float] = {
    "ing think": 10.0,
    "bis": 10.0,
    "ecb": 10.0,
    "fed": 10.0,
    "federal reserve": 10.0,
    "bank of england": 9.0,
    "bank of japan": 9.0,
    "nber": 8.0,
    "bloomberg": 7.0,
    "financial times": 7.0,
    "the economist": 6.0,
    "fxstreet": 5.0,
    "investing": 3.0,
    "seeking alpha": 3.0,
    "nasdaq": 3.0,
    "cnbc": 3.0,
    "marketwatch": 2.0,
    "elsevier/ssrn": -3.0,
}

# Routing patterns (avoid routing by `text_source == 'pdf'` since Investing/FXStreet use PDFs).
PAPER_SOURCE_PATTERNS: tuple[str, ...] = (
    "arxiv",
    "q-fin",
    "ssrn",
    "nber",
    "bis wp",
    "bis hub",
    "ecb research",
    "monetary (nep)",
    "amundi research",
    "working paper",
    "local pdf",
    "journal",
)

NEWS_SOURCE_PATTERNS: tuple[str, ...] = (
    "investing",
    "ing think",
    "bloomberg",
    "fxstreet",
    "seeking alpha",
    "cnbc",
    "marketwatch",
    "financial times",
    "nasdaq",
    "the economist",
    "eurostat",
    "press",
    "speeches",
    "bank of japan",
    "x/twitter",
)

# Publisher/placeholder strings that must never appear as traded assets.
IGNORED_ASSET_NAMES: frozenset[str] = frozenset(
    {
        "n/a",
        "na",
        "none",
        "null",
        "ing",
        "ing think",
        "investing",
        "investing.com",
        "bloomberg",
        "fxstreet",
        "seeking alpha",
        "reuters",
        "bis",
        "ssrn",
    }
)

# Canonical ticker / asset aliases to prevent fragmented rollups across LFM3 outputs.
ASSET_ALIASES: dict[str, str] = {
    "nvidia": "NVDA",
    "nvidia (nvda)": "NVDA",
    "nvda": "NVDA",
    "bitcoin": "BTC/USD",
    "bitcoin (btc)": "BTC/USD",
    "btc": "BTC/USD",
    "btc/usd": "BTC/USD",
    "ethereum": "ETH/USD",
    "eth": "ETH/USD",
    "eth/usd": "ETH/USD",
    "usd/dxy": "DXY",
    "dxy": "DXY",
    "us dollar": "DXY",
    "dollar": "DXY",
    "eur/usd": "EUR/USD",
    "eurusd": "EUR/USD",
    "usd/jpy": "USD/JPY",
    "usdjpy": "USD/JPY",
    "gbp/usd": "GBP/USD",
    "gbpusd": "GBP/USD",
    "gold": "XAU/USD",
    "xau/usd": "XAU/USD",
    "xauusd": "XAU/USD",
    "oil": "BRENT/OIL",
    "brent": "BRENT/OIL",
    "wti": "BRENT/OIL",
    "oil/brent": "BRENT/OIL",
    "energy/oil": "BRENT/OIL",
    "crude oil": "BRENT/OIL",
    "natural gas": "NATGAS",
    "us natural gas": "NATGAS",
    "natgas": "NATGAS",
    "s&p 500": "SPX",
    "sp500": "SPX",
    "spx": "SPX",
    "nasdaq": "NDX",
    "nasdaq 100": "NDX",
    "ndx": "NDX",
    "us10y": "US10Y",
    "us 10y": "US10Y",
    "us treasury": "US10Y",
    "10-year treasury": "US10Y",
}


class Settings(BaseModel):
    """Runtime settings for embedding, vector scoring, indexing, and selective LFM3."""

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    embed_model: str = Field(default="qwen3-embedding:0.6b")
    embed_dim: int = Field(default=256, ge=64, le=4096)
    embed_num_ctx: int = Field(default=2048, ge=256, le=32768)
    embed_keep_alive: str = Field(default="60s")
    llm_model: str = Field(default="lfm3:latest")
    research_db_path: str = Field(
        default_factory=lambda: os.getenv("RESEARCH_DB_PATH", "research.db")
    )
    noise_gate_threshold: float = Field(default=38.0, ge=0.0, le=100.0)
    supervised_head_path: str | None = Field(default=DEFAULT_SUPERVISED_HEAD_PATH)
    use_llm_by_default: bool = Field(default=False)
    top_k_llm: int | None = Field(default=None, ge=1)
    llm_importance_threshold: float = Field(default=62.0, ge=0.0, le=100.0)
    top_k_papers_llm: int | None = Field(default=None, ge=1)
    paper_applicability_threshold: float = Field(default=62.0, ge=0.0, le=100.0)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    http_timeout_seconds: float = Field(default=120.0, gt=0.0)
    chunk_words: int = Field(default=350, ge=50)
    overlap_words: int = Field(default=50, ge=0)
    max_body_chunks: int = Field(default=12, ge=1)
