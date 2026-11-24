"""End-to-end V1 demo: sample Research Platform DB, index, analyze with LFM3, benchmark, and render report."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from embedding_prop import (
    HybridIndex,
    OllamaEmbedder,
    Settings,
    TraderAnalyzer,
    aggregate_market_sentiment,
    chunk_document,
    load_sample_from_research_db,
    run_bilingual_retrieval_benchmark,
)
from embedding_prop.report import render_html_report


def main() -> None:
    console = Console()
    settings = Settings()

    console.print("[bold cyan]1. Sampling real documents from Research Platform (read-only)...[/]")
    docs = load_sample_from_research_db(settings.research_db_path, limit_per_bucket=3)
    console.print(f"Loaded {len(docs)} documents across ING THINK, Investing.com, PDFs, Macro & SSRN noise.")

    embedder = OllamaEmbedder(settings)
    analyzer = TraderAnalyzer(settings=settings, embedder=embedder)

    try:
        console.print("[bold cyan]2. Chunking & building HybridIndex (qwen3-embedding:0.6b 512d + BM25)...[/]")
        all_chunks = []
        for doc in docs:
            all_chunks.extend(chunk_document(doc))
        chunk_vecs = embedder.embed([c.text for c in all_chunks])

        index = HybridIndex()
        index.add_chunks(all_chunks, chunk_vecs)
        save_stats = index.save(Path("data/v1_index"))
        console.print(
            f"Indexed {save_stats['chunk_count']} chunks "
            f"(vectors.npz={save_stats['vectors_bytes']/1024:.1f} KB, meta={save_stats['meta_bytes']/1024:.1f} KB)"
        )

        console.print("[bold cyan]3. Running Stage 1 Semantic Gate + Stage 2 LFM3 analysis...[/]")
        analyses = analyzer.analyze_batch(docs)
        market = aggregate_market_sentiment(analyses)

        console.print("[bold cyan]4. Running bilingual FR/EN retrieval benchmark (Dense vs BM25 vs Hybrid)...[/]")
        benchmark = run_bilingual_retrieval_benchmark(embedder=embedder, extra_docs=docs)

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)

        json_payload = {
            "market_sentiment": market.model_dump(),
            "benchmark": benchmark,
            "documents": [a.model_dump() for a in analyses],
        }
        json_path = out_dir / "v1_results.json"
        json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        html_path = render_html_report(analyses, market, benchmark, out_dir / "v1_report.html")

        # Console summary table
        tbl = Table(title="embedding_prop V1 — Ranked Documents")
        tbl.add_column("Imp", justify="right", style="bold")
        tbl.add_column("Rel", justify="right")
        tbl.add_column("Source", style="cyan")
        tbl.add_column("Depth")
        tbl.add_column("Zones")
        tbl.add_column("Sent")
        tbl.add_column("Title", max_width=46)
        tbl.add_column("Assets / Gate", max_width=32)

        for a in analyses:
            assets_txt = (
                "SKIPPED (noise)"
                if a.skipped_llm
                else ", ".join(f"{x.asset}({x.direction[0].upper()})" for x in a.assets[:3])
            )
            tbl.add_row(
                f"{a.importance_score:.0f}",
                f"{a.semantic_relevance_score:.0f}",
                a.source[:18],
                a.content_depth,
                ",".join(a.monetary_zones),
                f"{a.overall_sentiment_label} ({a.overall_sentiment_score:+.2f})",
                a.title[:46],
                assets_txt,
            )
        console.print(tbl)

        console.print(
            f"\n[bold green]Global Market Sentiment:[/] {market.global_label.upper()} "
            f"({market.global_weighted_sentiment:+.3f}) | "
            f"Relevant={market.relevant_docs}/{market.total_docs}, Skipped noise={market.skipped_noise_docs}"
        )
        console.print("[bold green]Retrieval Benchmark:[/]", benchmark["retrieval"])
        console.print(
            f"[bold]Storage (chunks={benchmark['indexed_chunks']}, {benchmark['embed_dim']}d):[/] "
            f"f32={benchmark['storage_bytes']['float32']/1024:.1f} KB -> "
            f"int8={benchmark['storage_bytes']['int8']/1024:.1f} KB "
            f"(cosine fidelity={benchmark['int8_cosine_fidelity']:.5f})"
        )
        console.print(f"[bold]Outputs written:[/] {json_path} & {html_path}")
    finally:
        analyzer.close()
        embedder.close()


if __name__ == "__main__":
    main()
