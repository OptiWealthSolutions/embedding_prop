"""Retrieval metrics (Recall@K, MRR), 16-query bilingual FR/EN benchmark, and V1 vs V2 comparison."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from .embedder import OllamaEmbedder, dequantize_int8, quantize_int8
from .index import HybridIndex
from .ingest import chunk_document
from .schemas import DocumentInput


def compute_retrieval_metrics(
    rankings: list[list[str]],
    expected_ids: list[set[str]],
) -> dict[str, float]:
    """Compute Recall@1, Recall@3, Recall@5, and Mean Reciprocal Rank (MRR)."""
    if not rankings or len(rankings) != len(expected_ids):
        raise ValueError("rankings and expected_ids must be non-empty and equal length")

    n = len(rankings)
    r1 = r3 = r5 = mrr = 0.0

    for ranked, expected in zip(rankings, expected_ids):
        if any(doc_id in expected for doc_id in ranked[:1]):
            r1 += 1.0
        if any(doc_id in expected for doc_id in ranked[:3]):
            r3 += 1.0
        if any(doc_id in expected for doc_id in ranked[:5]):
            r5 += 1.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in expected:
                mrr += 1.0 / rank
                break

    return {
        "recall_at_1": round(r1 / n, 3),
        "recall_at_3": round(r3 / n, 3),
        "recall_at_5": round(r5 / n, 3),
        "mrr": round(mrr / n, 3),
    }


def _golden_bilingual_corpus() -> tuple[list[DocumentInput], list[tuple[str, set[str]]]]:
    """Curated bilingual FR/EN financial corpus + 16 cross-lingual & acronym queries."""
    docs = [
        DocumentInput(
            id="gold_ecb",
            title="ECB Signals Patience Before Cutting Deposit Rate Amid Sticky Services Inflation",
            source="ING THINK",
            text_source="html",
            abstract=(
                "Governing Council hawks warn that eurozone wage growth and sticky services inflation "
                "keep upward pressure on short-end EUR rates and support EUR/USD."
            ),
        ),
        DocumentInput(
            id="gold_boj",
            title="USD/JPY Tests 155 as Bank of Japan Weighs Yield Curve Adjustments",
            source="Investing.com",
            text_source="snippet",
            abstract="Traders price higher odds of FX intervention and a BoJ policy normalization move.",
        ),
        DocumentInput(
            id="gold_cvar",
            title="Robust Tail-Risk Portfolio Optimization Using Conditional Value-at-Risk (CVaR)",
            source="arXiv q-fin",
            text_source="pdf",
            abstract=(
                "We formulate a convex programming framework minimizing Expected Shortfall (CVaR) under "
                "regime-switching volatility clustering and transaction costs."
            ),
        ),
        DocumentInput(
            id="gold_oat",
            title="France OAT-Bund 10Y Spread Widens on Fiscal Deficit Concerns",
            source="Bloomberg Markets",
            text_source="html",
            abstract=(
                "French sovereign yields climbed relative to German Bunds after revised budget deficit "
                "projections raised issuance supply concerns in Eurozone fixed income."
            ),
        ),
        DocumentInput(
            id="gold_oil",
            title="Brent Crude Rallies Past $84 After OPEC+ Extends Voluntary Output Cuts",
            source="Investing.com",
            text_source="snippet",
            abstract="Tighter physical supply expectations lift energy equities and inflation breakevens.",
        ),
        DocumentInput(
            id="gold_gold",
            title="Gold Holds Near Record Highs as US Real Yields Retreat",
            source="FXStreet Macro",
            text_source="html",
            abstract="Lower 10-year TIPS real yields and central bank reserve buying bolster XAU/USD.",
        ),
        DocumentInput(
            id="gold_btc",
            title="Les flux entrants sur les ETF Bitcoin spot accélèrent malgré la volatilité des taux",
            source="Research Note FR",
            text_source="abstract",
            abstract=(
                "Les allocations institutionnelles sur le Bitcoin et Ethereum restent soutenues "
                "avec des entrées nettes quotidiennes supérieures aux émissions des mineurs."
            ),
        ),
        DocumentInput(
            id="gold_nvda",
            title="Semiconductor Capex Boom Lifts AI Chipmakers and Nasdaq Guidance",
            source="Seeking Alpha",
            text_source="html",
            abstract=(
                "Hyperscaler data center spending accelerates demand for GPUs, lifting NVDA revenue "
                "expectations and high-beta US tech equities."
            ),
        ),
        DocumentInput(
            id="gold_vol",
            title="VIX Term Structure Inversion Signals Acute Near-Term Hedging Demand",
            source="Quant Desk",
            text_source="abstract",
            abstract=(
                "Front-month implied volatility spikes above 3-month futures as S&P 500 put skew "
                "steepens ahead of FOMC."
            ),
        ),
        DocumentInput(
            id="gold_gilt",
            title="UK Gilt Yields Surge After Surprise Services CPI Print Delays BoE Cut",
            source="Financial Times",
            text_source="html",
            abstract=(
                "British 2-year gilt yields jumped 14 bps as persistent UK inflation pushed back "
                "Bank of England easing expectations and lifted GBP/USD."
            ),
        ),
        DocumentInput(
            id="gold_noise",
            title="Sentinel Node Biopsy Outcomes in Early Stage Oral Oncology",
            source="Elsevier/SSRN",
            text_source="abstract",
            abstract="Clinical hospital cohort comparing surgical survival rates in head and neck patients.",
        ),
    ]

    queries: list[tuple[str, set[str]]] = [
        ("Politique monétaire BCE inflation des services et taux euro", {"gold_ecb"}),
        ("Optimisation de portefeuille par risque extrême et Expected Shortfall CVaR", {"gold_cvar"}),
        ("Intervention sur le yen japonais et taux de la BoJ USD/JPY", {"gold_boj"}),
        ("Écart de taux entre dette souveraine française OAT et Bund allemand", {"gold_oat"}),
        ("Prix du pétrole Brent et réduction de production OPEC+", {"gold_oil"}),
        ("Real interest rates impact on XAU/USD precious metals", {"gold_gold"}),
        ("Institutional spot ETF inflows into Bitcoin cryptocurrency", {"gold_btc"}),
        ("GPU hyperscaler capex driving NVDA and Nasdaq earnings", {"gold_nvda"}),
        ("Options skew and VIX futures term structure inversion", {"gold_vol"}),
        ("Eurozone fixed income fiscal deficit sovereign yields", {"gold_oat"}),
        ("Hausse des taux Gilts britanniques et report de baisse Bank of England", {"gold_gilt"}),
        ("GBP/USD reaction to UK sticky inflation and BoE rates", {"gold_gilt"}),
        ("Compression du risque de queue par programmation convexe en finance quant", {"gold_cvar"}),
        ("Pression sur le taux de dépôt européen et croissance salariale", {"gold_ecb"}),
        ("Marché crypto allocations institutionnelles Bitcoin et Ethereum en France", {"gold_btc"}),
        ("10-year TIPS yields and central bank gold reserve demand", {"gold_gold"}),
    ]
    return docs, queries


def run_bilingual_retrieval_benchmark(
    embedder: OllamaEmbedder,
    extra_docs: list[DocumentInput] | None = None,
) -> dict:
    """Benchmark Dense vs BM25 vs Hybrid retrieval and report latency + compression stats."""
    golden_docs, queries = _golden_bilingual_corpus()
    corpus_docs = list(golden_docs)
    if extra_docs:
        seen = {d.id for d in corpus_docs}
        for d in extra_docs:
            if d.id not in seen:
                corpus_docs.append(d)
                seen.add(d.id)

    all_chunks = []
    for doc in corpus_docs:
        all_chunks.extend(chunk_document(doc))

    texts = [c.text for c in all_chunks]
    t0 = time.perf_counter()
    chunk_vecs = embedder.embed(texts)
    embed_total_ms = (time.perf_counter() - t0) * 1000.0

    idx = HybridIndex()
    idx.add_chunks(all_chunks, chunk_vecs)

    q_texts = [q for q, _ in queries]
    q_vecs = embedder.embed(q_texts)

    modes = {"dense_only": 1.0, "bm25_only": 0.0, "hybrid_0.7": 0.7}
    mode_metrics: dict[str, dict[str, float]] = {}

    for mode_name, alpha in modes.items():
        rankings: list[list[str]] = []
        expected: list[set[str]] = []
        for (q_str, exp_set), q_vec in zip(queries, q_vecs):
            hits = idx.search(q_str, q_vec, top_k=10, alpha=alpha, chunk_type="identity")
            rankings.append([h.doc_id for h in hits])
            expected.append(exp_set)
        mode_metrics[mode_name] = compute_retrieval_metrics(rankings, expected)

    q_int8, scales = quantize_int8(chunk_vecs)
    recon = dequantize_int8(q_int8, scales)
    cosine_fidelity = float(np.mean(np.sum(chunk_vecs * recon, axis=1)))

    n_vecs, dim = chunk_vecs.shape
    return {
        "corpus_docs": len(corpus_docs),
        "indexed_chunks": len(all_chunks),
        "query_count": len(queries),
        "embed_dim": dim,
        "avg_embed_ms_per_chunk": round(embed_total_ms / max(1, len(all_chunks)), 2),
        "storage_bytes": {
            "float32": n_vecs * dim * 4,
            "float16": n_vecs * dim * 2,
            "int8": n_vecs * dim + n_vecs * 2,
        },
        "int8_cosine_fidelity": round(cosine_fidelity, 5),
        "retrieval": mode_metrics,
    }


def build_v1_vs_v2_comparison(
    v1_json_path: str | Path,
    v2_payload: dict,
) -> dict:
    """Compare measured V1 and V2 metrics cleanly from saved artifacts."""
    p1 = Path(v1_json_path)
    if not p1.exists():
        return {"v1_available": False}

    v1 = json.loads(p1.read_text(encoding="utf-8"))
    v1_docs = v1.get("documents", [])
    v2_docs = v2_payload.get("documents", [])

    v1_llm_calls = [d for d in v1_docs if not d.get("skipped_llm", False)]
    v2_llm_calls = [d for d in v2_docs if not d.get("skipped_llm", False)]

    v1_fallbacks = sum(1 for d in v1_llm_calls if str(d.get("summary", "")).startswith("LFM3 fallback"))
    v2_fallbacks = sum(1 for d in v2_llm_calls if str(d.get("summary", "")).startswith("LFM3 fallback"))

    v1_llm_sec = sum(d.get("llm_ms", 0.0) for d in v1_llm_calls) / 1000.0
    v2_llm_sec = sum(d.get("llm_ms", 0.0) for d in v2_llm_calls) / 1000.0

    v1_bench = v1.get("benchmark", {})
    v2_bench = v2_payload.get("benchmark", {})

    v1_dim = v1_bench.get("embed_dim", 512)
    v2_dim = v2_bench.get("embed_dim", 256)

    return {
        "v1_available": True,
        "v1": {
            "docs_tested": len(v1_docs),
            "embed_dim": v1_dim,
            "persisted_format": "float16",
            "bytes_per_10k_docs": 10000 * v1_dim * 2,
            "avg_embed_ms_per_chunk": v1_bench.get("avg_embed_ms_per_chunk", 0.0),
            "llm_calls": len(v1_llm_calls),
            "llm_call_rate_pct": round(100.0 * len(v1_llm_calls) / max(1, len(v1_docs)), 1),
            "llm_gpu_seconds": round(v1_llm_sec, 2),
            "llm_fallback_count": v1_fallbacks,
            "llm_json_success_pct": round(100.0 * (len(v1_llm_calls) - v1_fallbacks) / max(1, len(v1_llm_calls)), 1),
            "noise_filtered": v1.get("market_sentiment", {}).get("skipped_noise_docs", 0),
            "hybrid_mrr": v1_bench.get("retrieval", {}).get("hybrid_0.7", {}).get("mrr", 0.0),
            "hybrid_recall_at_1": v1_bench.get("retrieval", {}).get("hybrid_0.7", {}).get("recall_at_1", 0.0),
        },
        "v2": {
            "docs_tested": len(v2_docs),
            "embed_dim": v2_dim,
            "persisted_format": "int8",
            "bytes_per_10k_docs": 10000 * (v2_dim + 2),
            "avg_embed_ms_per_chunk": v2_bench.get("avg_embed_ms_per_chunk", 0.0),
            "llm_calls": len(v2_llm_calls),
            "llm_call_rate_pct": round(100.0 * len(v2_llm_calls) / max(1, len(v2_docs)), 1),
            "llm_gpu_seconds": round(v2_llm_sec, 2),
            "llm_fallback_count": v2_fallbacks,
            "llm_json_success_pct": round(100.0 * (len(v2_llm_calls) - v2_fallbacks) / max(1, len(v2_llm_calls)), 1),
            "noise_filtered": v2_payload.get("market_sentiment", {}).get("skipped_noise_docs", 0),
            "hybrid_mrr": v2_bench.get("retrieval", {}).get("hybrid_0.7", {}).get("mrr", 0.0),
            "hybrid_recall_at_1": v2_bench.get("retrieval", {}).get("hybrid_0.7", {}).get("recall_at_1", 0.0),
            "total_wall_seconds": v2_payload.get("timing", {}).get("total_wall_seconds", 0.0),
        },
    }
