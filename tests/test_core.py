"""Unit tests for chunking, incremental int8 indexing, calibration, normalization, and aggregation."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np

from embedding_prop.analyzer import (
    _extract_json_payload,
    aggregate_market_sentiment,
    consistent_sentiment_label,
    normalize_asset_name,
)
from embedding_prop.embedder import RidgeCalibrationHead, dequantize_int8, quantize_int8
from embedding_prop.eval import compute_retrieval_metrics
from embedding_prop.index import HybridIndex
from embedding_prop.ingest import build_identity_text, chunk_document, classify_doc_kind, clean_text
from embedding_prop.llm_format import format_llm_record
from embedding_prop.papers import summarize_paper_corpus
from embedding_prop.schemas import (
    AssetImpact,
    DocumentAnalysis,
    DocumentInput,
    PaperClassification,
    StrategyMatch,
)
from embedding_prop.sentiment import SentimentRecord, compute_market_sentiment_indicator


def test_chunk_document_identity_and_placeholder_abstract():
    snip = DocumentInput(
        id="doc_snip",
        title="ECB holds rates steady ahead of Q4 CPI",
        source="Investing.com",
        text_source="snippet",
        abstract="Click link for abstract.",
        full_text="",
    )
    identity = build_identity_text(snip)
    assert "Click link for abstract" not in identity
    assert "[Investing.com] ECB holds rates steady" in identity

    chunks = chunk_document(snip)
    assert len(chunks) == 1
    assert chunks[0].chunk_type == "identity"

    long_body = " ".join(f"word{i}" for i in range(600))
    pdf_doc = DocumentInput(
        id="doc_pdf",
        title="Tail Risk Hedging Paper",
        source="BIS",
        text_source="pdf",
        abstract="Convexity in macro tail hedges.",
        full_text=long_body,
    )
    pdf_chunks = chunk_document(pdf_doc, chunk_words=250, overlap_words=50)
    assert pdf_chunks[0].chunk_type == "identity"
    assert len(pdf_chunks) >= 3
    assert all(c.chunk_type == "body" for c in pdf_chunks[1:])


def test_hybrid_index_int8_persistence_and_incremental(tmp_path):
    d1 = DocumentInput(id="d1", title="ECB rate cut EUR/USD outlook", source="ING", text_source="html")
    d2 = DocumentInput(id="d2", title="CVaR tail risk portfolio optimization", source="arXiv", text_source="pdf")

    class FakeEmbedder:
        def embed(self, texts: list[str]) -> np.ndarray:
            vecs = []
            for t in texts:
                if "CVaR" in t:
                    vecs.append([0.05, 0.95, 0.0, 0.0])
                else:
                    vecs.append([0.95, 0.05, 0.0, 0.0])
            return np.asarray(vecs, dtype=np.float32)

    idx = HybridIndex()
    stats1 = idx.add_documents_incremental([d1, d2], FakeEmbedder())
    assert stats1["added_docs"] == 2
    assert stats1["skipped_docs"] == 0

    stats2 = idx.add_documents_incremental([d1, d2], FakeEmbedder())
    assert stats2["added_docs"] == 0
    assert stats2["skipped_docs"] == 2

    save_info = idx.save(tmp_path / "idx_v2")
    assert (tmp_path / "idx_v2" / "vectors_int8.npz").exists()
    assert save_info["doc_count"] == 2

    reloaded = HybridIndex.load(tmp_path / "idx_v2")
    assert reloaded.indexed_doc_ids == {"d1", "d2"}
    hits = reloaded.search("CVaR portfolio", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert hits[0].doc_id == "d2"


def test_quantize_int8_preserves_cosine_similarity():
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(25, 256)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    q, scales = quantize_int8(vecs)
    recon = dequantize_int8(q, scales)
    cos = np.sum(vecs * recon, axis=1)
    assert float(np.min(cos)) > 0.995
    assert q.dtype == np.int8


def test_ridge_calibration_head():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 16)).astype(np.float32)
    true_w = rng.normal(size=16).astype(np.float32)
    y = 50.0 + X @ true_w
    head = RidgeCalibrationHead(l2_reg=0.1).fit(X, y)
    preds = head.predict(X, clip_range=(0.0, 100.0))
    assert float(np.mean(np.abs(preds - y))) < 1.0


def test_compute_retrieval_metrics():
    rankings = [
        ["a", "b", "c"],
        ["x", "y", "z"],
        ["m", "n", "o", "p"],
    ]
    expected = [{"a"}, {"z"}, {"p"}]
    metrics = compute_retrieval_metrics(rankings, expected)
    assert metrics["recall_at_1"] == round(1 / 3, 3)
    assert metrics["recall_at_3"] == round(2 / 3, 3)
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == round((1.0 + 1 / 3 + 1 / 4) / 3, 3)


def test_aggregate_market_sentiment_excludes_noise():
    analyses = [
        DocumentAnalysis(
            doc_id="1",
            title="Fed hawkish surprise",
            source="ING THINK",
            content_depth="full_text",
            is_financial_relevant=True,
            semantic_relevance_score=85.0,
            importance_score=80.0,
            themes=["Central Banks & Rates"],
            summary="Hawkish Fed supports USD.",
            assets=[
                AssetImpact(
                    asset="USD/DXY",
                    asset_class="FX",
                    direction="bullish",
                    conviction=0.8,
                    rationale="Higher for longer rates.",
                )
            ],
            monetary_zones=["USD"],
            overall_sentiment_label="bullish",
            overall_sentiment_score=0.6,
            analysis_tier="lfm3_enriched",
        ),
        DocumentAnalysis(
            doc_id="2",
            title="Wildlife conservation study",
            source="SSRN",
            content_depth="snippet_only",
            is_financial_relevant=False,
            semantic_relevance_score=10.0,
            importance_score=4.0,
            themes=[],
            summary="Noise.",
            assets=[],
            monetary_zones=["GLB"],
            overall_sentiment_label="bearish",
            overall_sentiment_score=-1.0,
            skipped_llm=True,
            analysis_tier="noise_filtered",
        ),
    ]
    agg = aggregate_market_sentiment(analyses)
    assert agg.relevant_docs == 1
    assert agg.skipped_noise_docs == 1
    assert agg.global_weighted_sentiment == 0.6
    assert agg.global_label == "bullish"
    assert agg.by_zone[0].zone == "USD"
    assert agg.by_asset[0].asset == "DXY"


def test_clean_text_normalization_and_consistency():
    raw = (
        "INVESTING.COM RISK WARNING The risk of trading is substantial. "
        "TRADING COMMODITY FUTURES, OPTIONS, CFD’S SPREAD BETTING AND FOREX "
        "INVOLVES HIGH RISKS AND CAN CAUSE YOU A COMPLETE LOSS OF YOUR FUNDS "
        "Actual article starts here."
    )
    assert clean_text(raw) == "Actual article starts here."

    trailing_only = (
        "TRADING COMMODITY FUTURES, OPTIONS, CFD’S SPREAD BETTING AND FOREX "
        "INVOLVES HIGH RISKS AND CAN CAUSE YOU A COMPLETE LOSS OF YOUR FUNDS "
        "Clean text remains."
    )
    assert clean_text(trailing_only) == "Clean text remains."

    broken_json = '```json\n{"importance_score": 82, "summary": "ok",}\n``` trailing note'
    parsed = _extract_json_payload(broken_json)
    assert parsed["importance_score"] == 82

    assert normalize_asset_name("NVIDIA (NVDA)") == "NVDA"
    assert normalize_asset_name("Bitcoin (BTC)") == "BTC/USD"
    assert normalize_asset_name("USD/DXY") == "DXY"
    assert normalize_asset_name("ING") == ""
    assert normalize_asset_name("N/A") == ""
    assert normalize_asset_name("Investing.com") == ""
    assert consistent_sentiment_label(0.30, "bearish") == "bullish"
    assert consistent_sentiment_label(-0.40, "bullish") == "bearish"


def test_classify_doc_kind_avoids_pdf_trap():
    # Investing.com & FXStreet often have text_source='pdf' in research.db -> must still route to 'news'
    inv_pdf = DocumentInput(
        id="n1",
        title="Global yields fall ahead of PCE",
        source="Investing.com",
        text_source="pdf",
    )
    fxs_pdf = DocumentInput(
        id="n2",
        title="EUR/USD technical outlook",
        source="FXStreet Macro",
        text_source="pdf",
    )
    bis_wp = DocumentInput(
        id="p1",
        title="Tail Risk Estimation in Sovereign Bonds",
        source="BIS WP",
        text_source="abstract",
    )
    nber = DocumentInput(
        id="p2",
        title="Monetary Transmission in Heterogeneous Agent Models",
        source="NBER",
        text_source="abstract",
    )
    assert classify_doc_kind(inv_pdf) == "news"
    assert classify_doc_kind(fxs_pdf) == "news"
    assert classify_doc_kind(bis_wp) == "paper"
    assert classify_doc_kind(nber) == "paper"


def test_summarize_paper_corpus_excludes_noise():
    papers = [
        PaperClassification(
            doc_id="p1",
            title="Rough Fractional Volatility Estimator",
            source="Elsevier/SSRN",
            content_depth="snippet_only",
            is_quant_relevant=True,
            relevance_score=95.0,
            trading_applicability_score=80.0,
            strategy_families=[StrategyMatch(family="Volatility, Options & Derivatives", score=0.72)],
            quant_concepts=["Rough / Stochastic Volatility"],
            methodology_type="econometric",
        ),
        PaperClassification(
            doc_id="p2",
            title="Sentinel Node Biopsy Outcomes",
            source="Elsevier/SSRN",
            content_depth="snippet_only",
            is_quant_relevant=False,
            relevance_score=2.0,
            trading_applicability_score=0.6,
            strategy_families=[],
            quant_concepts=[],
            analysis_tier="noise_filtered",
        ),
    ]
    summary = summarize_paper_corpus(papers)
    assert summary.total_papers == 2
    assert summary.relevant_papers == 1
    assert summary.skipped_noise_papers == 1
    assert summary.by_family[0].family == "Volatility, Options & Derivatives"
    assert summary.top_concepts[0] == ("Rough / Stochastic Volatility", 1)


def test_format_llm_record_news_and_paper_compact():
    news = DocumentAnalysis(
        doc_id="12345678-aaaa-bbbb-cccc-111122223333",
        title="Dollar drops ahead of PCE",
        source="Investing.com",
        published_date="2026-11-24T09:00:00Z",
        content_depth="snippet_only",
        is_financial_relevant=True,
        semantic_relevance_score=95.0,
        importance_score=78.0,
        themes=["FX & Currencies"],
        summary="Snippet notes USD pullback.",
        assets=[
            AssetImpact(
                asset="DXY",
                asset_class="FX",
                direction="bearish",
                conviction=0.8,
                rationale="Lower yields.",
            )
        ],
        monetary_zones=["USD"],
        overall_sentiment_label="bearish",
        overall_sentiment_score=-0.45,
        analysis_tier="lfm3_enriched",
    )
    rec = format_llm_record(news)
    assert rec["ref"] == "RP-12345678"
    assert rec["evidence"] == "snippet_only"
    assert "warning" in rec
    assert rec["signal"]["assets"][0]["t"] == "DXY"
    assert rec["importance_0_100"] == 78.0

    paper = PaperClassification(
        doc_id="abcdef12-0000-1111-2222-333344445555",
        title="CVaR Optimization",
        source="BIS WP",
        content_depth="full_text",
        is_quant_relevant=True,
        relevance_score=99.0,
        trading_applicability_score=84.0,
        strategy_families=[StrategyMatch(family="Portfolio Optimization & Tail Risk", score=0.88)],
        quant_concepts=["CVaR / Expected Shortfall"],
        methodology_type="theoretical",
        research_question="How to minimize CVaR?",
        trading_takeaway="Use convex solver.",
        analysis_tier="lfm3_enriched",
    )
    prec = format_llm_record(paper)
    assert prec["doc_kind"] == "paper"
    assert "warning" not in prec
    assert prec["quant"]["applicability_0_100"] == 84.0


def test_market_sentiment_indicator_percentile_and_exclusions():
    now = datetime(2026, 11, 24, 12, 0, 0)
    records = []
    # 30 days of neutral-slightly negative trailing history (~ -0.10), 6 news/day
    for d in range(1, 31):
        day_dt = now - timedelta(days=d)
        for j in range(6):
            records.append(
                SentimentRecord(
                    published_date=day_dt - timedelta(hours=j),
                    sentiment_score=-0.10 if j % 2 == 0 else -0.05,
                    impact_score=70.0,
                    zones=["USD", "EUR"] if j % 2 == 0 else ["USD"],
                    doc_kind="news",
                    analysis_engine="legacy",
                )
            )
    # Current strong bullish news over last 2 days
    for h in (2, 6, 12, 20, 30, 40):
        records.append(
            SentimentRecord(
                published_date=now - timedelta(hours=h),
                sentiment_score=0.75,
                impact_score=85.0,
                zones=["USD"],
                doc_kind="news",
                analysis_engine="embedding_prop_v3",
            )
        )
    # Academic paper & noise rows that MUST be excluded from Market Sentiment
    for h in (1, 3, 4):
        records.append(
            SentimentRecord(
                published_date=now - timedelta(hours=h),
                sentiment_score=-1.0,
                impact_score=95.0,
                zones=["USD"],
                doc_kind="paper",
            )
        )
        records.append(
            SentimentRecord(
                published_date=now - timedelta(hours=h),
                sentiment_score=-1.0,
                impact_score=95.0,
                zones=["USD"],
                doc_kind="news",
                analysis_tier="noise_filtered",
            )
        )

    ind = compute_market_sentiment_indicator(
        records, now=now, window_days=7, lookback_days=30, half_life_hours=72.0
    )
    assert ind.calibration_status == "calibrated"
    assert ind.raw_score > 0.1
    assert ind.normalized_0_100 > 55.0
    assert ind.historical_percentile is not None and ind.historical_percentile > 90.0
    assert ind.regime == "EXTREME_GREED"
    assert ind.z_score is not None and ind.z_score > 2.0
    assert ind.engine_coverage["embedding_prop_v3"] == 6
    usd = next(z for z in ind.zones if z.zone == "USD")
    eur = next(z for z in ind.zones if z.zone == "EUR")
    assert usd.relative_rank == 1
    assert eur.regime == "NEUTRAL"


def test_supervised_trader_head_roundtrip_and_cv(tmp_path) -> None:
    from embedding_prop.supervised import SupervisedTraderHead

    rng = np.random.default_rng(7)
    n = 40
    F_imp = rng.normal(0.0, 1.0, size=(n, 15)).astype(np.float32)
    F_sent = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)

    y_imp = np.clip(50.0 + 18.0 * F_imp[:, 0] - 12.0 * F_imp[:, 8], 0.0, 100.0).astype(np.float32)
    y_sent = np.clip(0.55 * F_sent[:, 0], -1.0, 1.0).astype(np.float32)
    y_rel = (y_imp >= 35.0).astype(np.float32)

    head = SupervisedTraderHead(imp_l2=0.5, sent_l2=0.05, rel_l2=0.5)
    oof = head.cross_validate(F_imp, F_sent, y_imp, y_sent, y_rel, n_folds=5, seed=42)
    assert len(oof) == n
    oof_imp = np.array([p.importance_score for p in oof], dtype=np.float32)
    oof_sent = np.array([p.sentiment_score for p in oof], dtype=np.float32)
    assert float(np.mean(np.abs(oof_imp - y_imp))) < 6.0
    assert float(np.mean(np.abs(oof_sent - y_sent))) < 0.2

    head.fit(F_imp, F_sent, y_imp, y_sent, y_rel)
    out_file = tmp_path / "supervised_head.npz"
    head.save(out_file)
    reloaded = SupervisedTraderHead.load(out_file)

    preds_orig = head.predict_batch(F_imp[:5], F_sent[:5])
    preds_load = reloaded.predict_batch(F_imp[:5], F_sent[:5])
    assert len(preds_orig) == len(preds_load) == 5
    for a, b in zip(preds_orig, preds_load):
        assert abs(a.importance_score - b.importance_score) < 1e-4
        assert abs(a.sentiment_score - b.sentiment_score) < 1e-4
        assert abs(a.relevance_prob - b.relevance_prob) < 1e-4
        assert a.is_relevant == b.is_relevant


def test_ollama_embedder_limits_context_and_keep_alive(monkeypatch) -> None:
    from embedding_prop.config import Settings
    from embedding_prop.embedder import OllamaEmbedder

    captured: dict = {}

    class DummyResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"embeddings": [[3.0, 4.0]]}

    embedder = OllamaEmbedder(Settings(embed_dim=64))
    monkeypatch.setattr(
        embedder._client,
        "post",
        lambda path, json=None: captured.update({"path": path, "json": json}) or DummyResp(),
    )
    out = embedder.embed(["test"])
    assert out.shape == (1, 2)
    assert captured["path"] == "/api/embed"
    assert captured["json"]["keep_alive"] == "60s"
    assert captured["json"]["options"] == {"num_ctx": 2048}



