"""End-to-end V2 demo: 50 recent Research Platform docs, incremental int8 index,
vector-first scoring + selective Top-K LFM3 enrichment, and V1 vs V2 comparison."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from embedding_prop import (
    HybridIndex,
    OllamaEmbedder,
    Settings,
    TraderAnalyzer,
    aggregate_market_sentiment,
    build_v1_vs_v2_comparison,
    load_recent_from_research_db,
    run_bilingual_retrieval_benchmark,
)
from embedding_prop.report import render_html_report


def main() -> None:
    console = Console()
    settings = Settings()  # V2 defaults: embed_dim=256, top_k_llm=6, llm_max_retries=1

    t_wall0 = time.perf_counter()
    console.print("[bold cyan]1. Loading 50 recent diverse documents from Research Platform (read-only)...[/]")
    docs = load_recent_from_research_db(settings.research_db_path, limit=50)
    console.print(f"Loaded {len(docs)} documents.")

    embedder = OllamaEmbedder(settings)
    analyzer = TraderAnalyzer(settings=settings, embedder=embedder)

    try:
        index_dir = Path("data/v2_index")
        if index_dir.exists():
            shutil.rmtree(index_dir)

        console.print("[bold cyan]2. Incremental int8 HybridIndex (256d MRL + BM25)...[/]")
        index = HybridIndex()
        pass1 = index.add_documents_incremental(docs, embedder)
        save_stats = index.save(index_dir)
        reloaded = HybridIndex.load(index_dir)
        pass2 = reloaded.add_documents_incremental(docs, embedder)
        console.print(
            f"Pass 1: added={pass1['added_docs']} docs ({pass1['added_chunks']} chunks) in {pass1['embed_ms']} ms | "
            f"Pass 2 (re-run): skipped={pass2['skipped_docs']}, added={pass2['added_docs']} | "
            f"int8 disk={save_stats['vectors_bytes']/1024:.1f} KB"
        )

        console.print(
            f"[bold cyan]3. Running V2 Vector-First Scoring (50 docs) + Selective LFM3 (Top-{settings.top_k_llm})...[/]"
        )
        t_ana0 = time.perf_counter()
        analyses = analyzer.analyze_batch(docs, selective_llm=True)
        ana_wall = time.perf_counter() - t_ana0
        market = aggregate_market_sentiment(analyses)

        console.print("[bold cyan]4. Running 16-query bilingual FR/EN retrieval benchmark...[/]")
        benchmark = run_bilingual_retrieval_benchmark(embedder=embedder, extra_docs=docs)
        total_wall = time.perf_counter() - t_wall0

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        v2_payload = {
            "timing": {
                "total_wall_seconds": round(total_wall, 2),
                "analysis_wall_seconds": round(ana_wall, 2),
                "index_pass1": pass1,
                "index_pass2": pass2,
                "index_save": save_stats,
            },
            "market_sentiment": market.model_dump(),
            "benchmark": benchmark,
            "documents": [a.model_dump() for a in analyses],
        }
        comparison = build_v1_vs_v2_comparison(out_dir / "v1_results.json", v2_payload)
        v2_payload["v1_vs_v2"] = comparison

        json_path = out_dir / "v2_results.json"
        json_path.write_text(json.dumps(v2_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        html_path = render_html_report(
            analyses, market, benchmark, out_dir / "v2_report.html", comparison=comparison
        )

        # Print Top 12 + any noise filtered docs
        tbl = Table(title="embedding_prop V2 — Top Ranked & Noise Gate Sample (50 docs)")
        tbl.add_column("Imp", justify="right", style="bold")
        tbl.add_column("Tier")
        tbl.add_column("Source", style="cyan")
        tbl.add_column("Depth")
        tbl.add_column("Zones")
        tbl.add_column("Sent")
        tbl.add_column("Title", max_width=44)
        tbl.add_column("Assets / Gate", max_width=28)

        shown = analyses[:12] + [a for a in analyses[12:] if not a.is_financial_relevant]
        for a in shown:
            assets_txt = (
                "SKIPPED (noise)"
                if a.analysis_tier == "noise_filtered"
                else (", ".join(f"{x.asset}({x.direction[0].upper()})" for x in a.assets[:3]) or "vector-scored")
            )
            tbl.add_row(
                f"{a.importance_score:.0f}",
                a.analysis_tier,
                a.source[:16],
                a.content_depth,
                ",".join(a.monetary_zones),
                f"{a.overall_sentiment_label} ({a.overall_sentiment_score:+.2f})",
                a.title[:44],
                assets_txt,
            )
        console.print(tbl)

        if comparison.get("v1_available"):
            c1, c2 = comparison["v1"], comparison["v2"]
            cmp_tbl = Table(title="V1 vs V2 Metrics Comparison")
            cmp_tbl.add_column("Metric")
            cmp_tbl.add_column("V1", justify="right")
            cmp_tbl.add_column("V2", justify="right", style="bold green")
            cmp_tbl.add_row("Docs analyzed", str(c1["docs_tested"]), str(c2["docs_tested"]))
            cmp_tbl.add_row("Embed dim & format", f"{c1['embed_dim']}d {c1['persisted_format']}", f"{c2['embed_dim']}d {c2['persisted_format']}")
            cmp_tbl.add_row("Storage / 10k chunks", f"{c1['bytes_per_10k_docs']/1024/1024:.2f} MB", f"{c2['bytes_per_10k_docs']/1024/1024:.2f} MB")
            cmp_tbl.add_row("LFM3 calls (%)", f"{c1['llm_calls']}/{c1['docs_tested']} ({c1['llm_call_rate_pct']}%)", f"{c2['llm_calls']}/{c2['docs_tested']} ({c2['llm_call_rate_pct']}%)")
            cmp_tbl.add_row("LFM3 GPU time", f"{c1['llm_gpu_seconds']:.2f}s", f"{c2['llm_gpu_seconds']:.2f}s")
            cmp_tbl.add_row("LFM3 JSON success", f"{c1['llm_json_success_pct']:.1f}%", f"{c2['llm_json_success_pct']:.1f}%")
            cmp_tbl.add_row("Hybrid R@1 / MRR", f"{c1['hybrid_recall_at_1']:.3f} / {c1['hybrid_mrr']:.3f}", f"{c2['hybrid_recall_at_1']:.3f} / {c2['hybrid_mrr']:.3f}")
            console.print(cmp_tbl)

        console.print(
            f"\n[bold green]Global Market Sentiment (50 docs):[/] {market.global_label.upper()} "
            f"({market.global_weighted_sentiment:+.3f}) | "
            f"Relevant={market.relevant_docs}/{market.total_docs}, Noise filtered={market.skipped_noise_docs} | "
            f"Analysis wall={ana_wall:.2f}s, Total wall={total_wall:.2f}s"
        )
        console.print(f"[bold]Outputs written:[/] {json_path} & {html_path}")
    finally:
        analyzer.close()
        embedder.close()


if __name__ == "__main__":
    main()
