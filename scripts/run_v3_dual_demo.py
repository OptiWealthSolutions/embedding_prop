"""End-to-end V3 Dual-Engine demo: shared backbone, separate News & Quant Paper tracks."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from embedding_prop import (
    HybridIndex,
    MarketNewsEngine,
    OllamaEmbedder,
    QuantPaperEngine,
    Settings,
    aggregate_market_sentiment,
    classify_doc_kind,
    load_dual_sample_from_research_db,
    summarize_paper_corpus,
)
from embedding_prop.report import render_dual_html_report


def main() -> None:
    console = Console()
    settings = Settings(top_k_llm=4, top_k_papers_llm=3)

    t_wall0 = time.perf_counter()
    console.print("[bold cyan]1. Loading 25 News + 25 Research Papers from Research Platform (read-only)...[/]")
    news_docs, paper_docs = load_dual_sample_from_research_db(
        settings.research_db_path, news_limit=25, papers_limit=25
    )
    news_routed_ok = sum(1 for d in news_docs if classify_doc_kind(d) == "news")
    paper_routed_ok = sum(1 for d in paper_docs if classify_doc_kind(d) == "paper")
    console.print(
        f"Router check: news={news_routed_ok}/{len(news_docs)} routed to 'news', "
        f"papers={paper_routed_ok}/{len(paper_docs)} routed to 'paper'."
    )

    # Single shared lightweight embedder (1.0 GB GPU) serving both engines
    embedder = OllamaEmbedder(settings)
    news_engine = MarketNewsEngine(settings=settings, embedder=embedder)
    paper_engine = QuantPaperEngine(settings=settings, embedder=embedder)

    try:
        for d in ("data/news_index", "data/papers_index"):
            p = Path(d)
            if p.exists():
                shutil.rmtree(p)

        console.print("[bold cyan]2. Building 2 separate int8 HybridIndexes (shared 256d backbone)...[/]")
        news_index = HybridIndex()
        news_idx_stats = news_index.add_documents_incremental(news_docs, embedder)
        news_save = news_index.save("data/news_index")

        papers_index = HybridIndex()
        paper_idx_stats = papers_index.add_documents_incremental(paper_docs, embedder)
        paper_save = papers_index.save("data/papers_index")

        embed_seconds = (news_idx_stats["embed_ms"] + paper_idx_stats["embed_ms"]) / 1000.0
        console.print(
            f"News index: {news_save['doc_count']} docs ({news_save['chunk_count']} chunks, {news_save['vectors_bytes']/1024:.1f} KB) | "
            f"Papers index: {paper_save['doc_count']} docs ({paper_save['chunk_count']} chunks, {paper_save['vectors_bytes']/1024:.1f} KB)"
        )

        console.print("[bold cyan]3. Running Track A (MarketNewsEngine) & Track B (QuantPaperEngine)...[/]")
        news_analyses = news_engine.analyze_batch(news_docs, selective_llm=True)
        market = aggregate_market_sentiment(news_analyses)

        paper_results = paper_engine.analyze_batch(paper_docs, selective_llm=True)
        paper_summary = summarize_paper_corpus(paper_results)

        # Cross-track query separation test
        q_news = "US PCE inflation bond yields and dollar strength"
        q_paper = "stochastic volatility estimation and portfolio tail risk CVaR"
        news_hits = news_index.search(q_news, embedder.embed_one(q_news), top_k=3, chunk_type="identity")
        paper_hits = papers_index.search(q_paper, embedder.embed_one(q_paper), top_k=3, chunk_type="identity")

        total_wall = time.perf_counter() - t_wall0
        timing = {
            "total_wall_seconds": round(total_wall, 2),
            "embed_seconds": round(embed_seconds, 2),
            "news_index_kb": round(news_save["vectors_bytes"] / 1024, 1),
            "papers_index_kb": round(paper_save["vectors_bytes"] / 1024, 1),
            "router_accuracy": {
                "news_routed_ok": news_routed_ok,
                "news_total": len(news_docs),
                "paper_routed_ok": paper_routed_ok,
                "paper_total": len(paper_docs),
            },
        }

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "timing": timing,
            "track_a_news": {
                "market_sentiment": market.model_dump(),
                "top_query": q_news,
                "top_query_hits": [
                    {"doc_id": h.doc_id, "score": round(h.score, 3), "text": h.text[:120]}
                    for h in news_hits
                ],
                "documents": [a.model_dump() for a in news_analyses],
            },
            "track_b_papers": {
                "corpus_summary": paper_summary.model_dump(),
                "top_query": q_paper,
                "top_query_hits": [
                    {"doc_id": h.doc_id, "score": round(h.score, 3), "text": h.text[:120]}
                    for h in paper_hits
                ],
                "papers": [p.model_dump() for p in paper_results],
            },
        }
        json_path = out_dir / "v3_dual_results.json"
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        html_path = render_dual_html_report(
            news_analyses, market, paper_results, paper_summary, timing, out_dir / "v3_dual_report.html"
        )

        # Print Track A summary
        t_news = Table(title="Track A — MarketNewsEngine (Top 8 News)")
        t_news.add_column("Imp", justify="right", style="bold")
        t_news.add_column("Tier")
        t_news.add_column("Source", style="cyan")
        t_news.add_column("Zones")
        t_news.add_column("Sent")
        t_news.add_column("Title", max_width=44)
        for a in news_analyses[:8]:
            t_news.add_row(
                f"{a.importance_score:.0f}",
                a.analysis_tier,
                a.source[:16],
                ",".join(a.monetary_zones),
                f"{a.overall_sentiment_label} ({a.overall_sentiment_score:+.2f})",
                a.title[:44],
            )
        console.print(t_news)
        console.print(
            f"[bold green]Track A Market Sentiment (News Only):[/] {market.global_label.upper()} "
            f"({market.global_weighted_sentiment:+.3f}) | Clean assets={len(market.by_asset)}"
        )

        # Print Track B summary
        t_pap = Table(title="Track B — QuantPaperEngine (Top 8 + Noise Gate)")
        t_pap.add_column("Quant", justify="right", style="bold")
        t_pap.add_column("Tier")
        t_pap.add_column("Source", style="cyan")
        t_pap.add_column("Primary Strategy Family", max_width=28)
        t_pap.add_column("Concepts", max_width=26)
        t_pap.add_column("Title", max_width=40)
        shown_p = paper_results[:8] + [p for p in paper_results[8:] if not p.is_quant_relevant]
        for p in shown_p:
            fam = p.strategy_families[0].family if p.strategy_families else "—"
            t_pap.add_row(
                f"{p.trading_applicability_score:.0f}",
                p.analysis_tier,
                p.source[:14],
                fam if p.is_quant_relevant else "NOISE",
                ", ".join(p.quant_concepts[:2]) if p.is_quant_relevant else "—",
                p.title[:40],
            )
        console.print(t_pap)
        console.print(
            f"[bold magenta]Track B Paper Summary:[/] Relevant={paper_summary.relevant_papers}/{paper_summary.total_papers}, "
            f"Noise filtered={paper_summary.skipped_noise_papers} | Total wall={total_wall:.2f}s"
        )
        console.print(f"[bold]Outputs written:[/] {json_path} & {html_path}")
    finally:
        news_engine.close()
        paper_engine.close()
        embedder.close()


if __name__ == "__main__":
    main()
