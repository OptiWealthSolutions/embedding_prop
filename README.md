<div align="center">

# embedding_prop

**Dual-Engine Financial Embeddings, Hybrid Retrieval & Zero-LLM Macro Scoring**

*Single local `qwen3-embedding:0.6b` backbone (256d Matryoshka + `int8` compression) powering both Market News scoring and Quantitative Paper classification — with pure-Python BM25 fusion and optional selective LLM enrichment.*

[![Python](https://img.shields.io/badge/Python-3.11%2B-0F172A?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-13%20passed-0F766E?style=flat-square)](#quickstart)
[![Embedder](https://img.shields.io/badge/Ollama-qwen3--embedding%3A0.6b-1D4ED8?style=flat-square)](#pipeline-architecture)
[![Speedup](https://img.shields.io/badge/Latency-26%20ms%2Fdoc%20(278%C3%97%20vs%20LLM)-334155?style=flat-square)](#benchmark-qwen3--ridge-vs-lfm-3)
[![Index](https://img.shields.io/badge/Index-int8%20MRL%20%2B%20BM25-475569?style=flat-square)](#core-engineering-decisions)

[Architecture](#pipeline-architecture) · [Benchmark](#benchmark-qwen3--ridge-vs-lfm-3) · [Design Decisions](#core-engineering-decisions) · [Structure](#repository-structure) · [Quickstart](#quickstart) · [Related Work](#related-work)

</div>

---

## Executive Highlights

Replacing per-article local LLM calls with a **Dual-Projection Supervised Ridge head** on top of frozen 256d `qwen3-embedding:0.6b` anchor projections delivers stronger importance calibration, higher relevance accuracy, and **100% deterministic JSON-free execution** at a fraction of the compute cost.

| Metric *(50-article Macro-Trader Golden Dataset)* | Qwen3 + Ridge *(5-fold OOF)* | Qwen3 Anchors *(Unsupervised)* | `lfm3:latest` *(Local LLM)* |
|---|---:|---:|---:|
| **Importance MAE** *(0–100 scale, lower better)* | **`15.19`** | `18.32` | `26.24` |
| **Importance RMSE** *(lower better)* | **`19.21`** | `24.48` | `33.00` |
| **Importance Pearson r** | **`+0.497`** | `+0.429` | `+0.325` |
| **Importance Spearman ρ** | `+0.336` | **`+0.362`** | `+0.260` |
| **Sentiment MAE** *(−1..+1, lower better)* | **`0.311`** | `0.320` | `0.358` |
| **Sentiment Pearson r** | `+0.580` | **`+0.617`** | `+0.542` |
| **Directional Accuracy** | `56.0%` | `54.0%` | **`68.0%`** |
| **Relevance Gate Accuracy** | **`92.0%`** | **`92.0%`** | `86.0%` |
| **Latency / Document** | **`26.0 ms`** *(1.30 s total)* | — | `7,224.5 ms` *(361.22 s total)* |
| **Schema Success Rate** | **`100.0%`** *(0 fallbacks)* | `100.0%` | `92.0%` *(4 fallbacks)* |

> **Takeaway:** On the 50-article macro-trader benchmark, Qwen3 + Supervised Ridge runs **~278× faster** than `lfm3:latest` with zero parsing fallbacks, **−42% importance MAE**, and **+6 pts relevance accuracy**. The LLM retains an edge on fine-grained directional polarity (`68%` vs. `56%`), making **vector-first scoring + optional Top-K LLM enrichment** the optimal latency/accuracy trade-off.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Ingestion & Cleaning<br/>(SQLite / PDF / Identity Framing)"] --> B["Source-Based Router<br/>(News vs. Quant Papers)"]
    B --> C["Shared OllamaEmbedder<br/>qwen3-embedding:0.6b · 256d MRL<br/>num_ctx=2048 · keep_alive=60s"]

    C --> D["Track A: MarketNewsEngine<br/>Dual-Projection Ridge Head<br/>Noise Gate · Asset Normalization"]
    D --> E["Percentile Sentiment Indicator<br/>90d rolling distribution<br/>exponential time decay"]

    C --> F["Track B: QuantPaperEngine<br/>Strategy Families · Quant Concepts<br/>Methodology · Applicability"]

    C --> G["Incremental HybridIndex<br/>int8 Dense + Pure-Python BM25"]
    D -. "Optional Top-K (use_llm=True)" .-> H["Selective LFM-3 Enrichment<br/>Token-efficient JSON output"]
    F -. "Optional Top-K (use_llm=True)" .-> H
```

1. **Ingestion & Routing (`ingest.py`, `config.py`)** — Cleans HTML/PDF documents, strips placeholder abstracts, frames identity headers for embedding, chunks long bodies (`350` words, `50`-word overlap), and routes by publisher pattern (never by `text_source == "pdf"`, since sell-side and FX news desks also distribute PDFs).
2. **Shared Local Backbone (`embedder.py`)** — Single `qwen3-embedding:0.6b` instance served via Ollama with Matryoshka truncation (`256d`), symmetric `int8` quantization, capped context (`num_ctx=2048`), and `keep_alive=60s` to bound VRAM footprint.
3. **Track A — Market News (`analyzer.py`, `supervised.py`, `sentiment.py`)** — Scores 100% of news/desk notes with zero LLM calls via `SupervisedTraderHead` (closed-form L2 Ridge over semantic anchor projections), applies institutional source-tier weighting, normalizes ticker aliases (`EURUSD` → `EUR/USD`, `Brent` → `BRENT/OIL`, etc.), and computes a 90-day percentile-ranked Market Sentiment Indicator excluding research papers and noise.
4. **Track B — Quantitative Papers (`papers.py`)** — Shares the exact same `OllamaEmbedder` (zero extra VRAM) to classify working papers into strategy families, quantitative concepts, methodology types, and trading applicability without forcing a bullish/bearish directional label.
5. **Hybrid Retrieval (`index.py`)** — Incremental `int8`-compressed dense vector store fused with a pure-Python BM25 index (no external vector DB required).
6. **Optional Selective LLM Enrichment (`analyzer.py`, `papers.py`, `llm_format.py`)** — Disabled by default (`use_llm_by_default=False`). When enabled, only high-importance / high-applicability documents are sent to `lfm3:latest` for compact, zero-bloat JSON summaries and asset-impact extraction.

---

## Core Engineering Decisions

| Design Choice | Problem Solved | Implementation |
|---|---|---|
| **Matryoshka 256d + `int8` compression** | Full-precision high-dim embeddings bloat disk and RAM on local machines. | Truncate `qwen3-embedding:0.6b` to 256d, L2-normalize, and store symmetric `int8` vectors with scale factors. |
| **Dual-Projection Supervised Ridge** | Unsupervised cosine similarity miscalibrates macro importance vs. equity fluff. | Project embeddings onto compact interpretable anchor features + closed-form L2 Ridge heads (`models/supervised_trader_v1.npz`, 2 KB). |
| **Strict Track A / Track B separation** | Academic papers pollute directional market sentiment gauges. | Route via `NEWS_SOURCE_PATTERNS` / `PAPER_SOURCE_PATTERNS`; compute sentiment strictly on Track A. |
| **90-day Percentile Sentiment** | Raw sentiment averages drift across news regimes and source mixes. | Importance-weighted exponential decay situated inside a rolling 90-day daily historical distribution. |
| **Bounded Ollama Runtime** | Local embedding servers silently retain large KV caches in VRAM. | Explicit `embed_num_ctx=2048` and `embed_keep_alive="60s"` defaults in `Settings`. |

---

## Benchmark: Qwen3 + Ridge vs. LFM-3

The head-to-head comparison is evaluated on `datasets/trader_golden_50.json` — 50 cross-asset macro, rates, FX, equity, commodity, and retail personal-finance articles graded on a unified rubric (`importance_score` 0–100, `sentiment_score` −1..+1, `is_relevant`, and `trader_rationale`).

- **Cross-validation:** 5-fold out-of-fold (OOF) CV for `SupervisedTraderHead` to prevent in-sample optimism.
- **Reproduce:** `python scripts/compare_qwen_vs_lfm3.py` (requires local Ollama with `qwen3-embedding:0.6b` and optionally `lfm3:latest`).
- **Scope note:** `datasets/trader_golden_50.json` stores truncated excerpts (≤2,000 characters) and source URLs solely for reproducible academic/benchmark evaluation.

---

## Repository Structure

```text
embedding_prop/
├── src/embedding_prop/
│   ├── __init__.py       # Public dual-engine API exports
│   ├── config.py         # Settings (Pydantic), source tiers, routing patterns, asset aliases
│   ├── schemas.py        # Typed Pydantic schemas for ingestion, analysis, papers & sentiment
│   ├── ingest.py         # Cleaning, PDF extraction, identity framing, chunking, DB loaders
│   ├── embedder.py       # OllamaEmbedder, MRL truncation, int8 quant, SemanticRouter, VectorScorer
│   ├── supervised.py     # Closed-form L2 Ridge multi-head trader calibrator
│   ├── analyzer.py       # Track A: MarketNewsEngine + optional selective LFM-3 enrichment
│   ├── papers.py         # Track B: QuantPaperEngine (shared backbone, zero extra VRAM)
│   ├── sentiment.py      # 90-day percentile-ranked Market Sentiment Indicator
│   ├── index.py          # Incremental int8 dense + pure-Python BM25 HybridIndex
│   ├── eval.py           # Recall@K, MRR, bilingual FR/EN retrieval benchmark, V1 vs V2 comparison
│   ├── llm_format.py     # Token-efficient JSON formatting for downstream LLM report writers
│   └── report.py         # Dark-mode institutional HTML dashboard generator
├── scripts/
│   ├── build_trader_golden_50.py  # Reconstructs the 50-article golden dataset from SQLite
│   ├── compare_qwen_vs_lfm3.py    # 5-fold OOF benchmark: Qwen3 + Ridge vs. LFM-3
│   ├── run_v1_demo.py             # Stage-1 gate + full LLM baseline
│   ├── run_v2_demo.py             # Vector-first + selective Top-K LLM enrichment
│   └── run_v3_dual_demo.py        # Dual-engine News + Quant Paper pipeline demo
├── models/
│   └── supervised_trader_v1.npz   # Pre-fitted 2 KB Ridge calibration weights
├── datasets/
│   └── trader_golden_50.json      # 50 graded cross-asset benchmark items
├── tests/
│   └── test_core.py               # 13 unit tests (routing, quant, Ridge, index, sentiment, Ollama opts)
├── pyproject.toml
└── uv.lock
```

---

## Quickstart

```bash
git clone https://github.com/OptiWealthSolutions/embedding_prop.git
cd embedding_prop

# Install with uv (or pip install -e ".[dev]")
uv sync --all-extras

# Run unit tests (no Ollama server or database required)
uv run pytest -v
```

### Running Live Pipelines (Local Ollama Required)

```bash
# Pull local models
ollama pull qwen3-embedding:0.6b
ollama pull lfm3:latest            # optional, only for Top-K enrichment & comparison

# Point to your local Research Platform SQLite database
export RESEARCH_DB_PATH="/path/to/research.db"

# Dual-engine V3 demo (Track A News + Track B Quant Papers)
uv run python scripts/run_v3_dual_demo.py

# Head-to-head 5-fold OOF benchmark on the 50-article golden set
uv run python scripts/compare_qwen_vs_lfm3.py
```

### Minimal Python API

```python
from embedding_prop import MarketNewsEngine, QuantPaperEngine, Settings

settings = Settings(use_llm_by_default=False)  # Zero-LLM vector-first mode
news_engine = MarketNewsEngine(settings)
paper_engine = QuantPaperEngine(settings, embedder=news_engine.embedder)  # Shared backbone
```

---

## Related Work

- **Local Macro Research Terminal**: [`Research-Platform`](https://github.com/OptiWealthSolutions/Research-Platform) — Upstream SQLite store aggregating central bank publications, sell-side desks, academic papers, and macro news.
- **Cross-Sectional FX Macro Engine**: [`fx-macro-edge-finder`](https://github.com/OptiWealthSolutions/fx-macro-edge-finder) — Multi-horizon Pure-PIT G8/G10 FX research engine.
- **Event-Driven Surprise Engine**: [`elsm-macro-surprise-engine`](https://github.com/OptiWealthSolutions/elsm-macro-surprise-engine) — Evans-Lyons macroeconomic news assimilation model.
