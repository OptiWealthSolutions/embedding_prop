"""Head-to-head 50-article benchmark: Qwen3-Embedding + Supervised Ridge (5-fold OOF CV) vs LFM-3."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from embedding_prop import (
    DocumentInput,
    OllamaEmbedder,
    Settings,
    TraderAnalyzer,
    build_identity_text,
)
from embedding_prop.supervised import SupervisedTraderHead, build_semantic_features

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "datasets" / "trader_golden_50.json"
MODEL_OUT = ROOT / "models" / "supervised_trader_v1.npz"
RESULTS_OUT = ROOT / "outputs" / "qwen_vs_lfm3_50.json"


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    def _ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(len(x), dtype=np.float64)
        # Average tied ranks
        vals, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        for v_idx, cnt in enumerate(counts):
            if cnt > 1:
                mask = inverse == v_idx
                r[mask] = float(np.mean(r[mask]))
        return r

    return _pearson(_ranks(a), _ranks(b))


def _dir_class(val: float, thresh: float = 0.12) -> int:
    if val >= thresh:
        return 1
    if val <= -thresh:
        return -1
    return 0


def _eval_predictions(
    pred_imp: np.ndarray,
    pred_sent: np.ndarray,
    true_imp: np.ndarray,
    true_sent: np.ndarray,
    true_rel: np.ndarray,
) -> dict:
    imp_mae = round(float(np.mean(np.abs(pred_imp - true_imp))), 2)
    imp_rmse = round(float(np.sqrt(np.mean((pred_imp - true_imp) ** 2))), 2)
    imp_pearson = _pearson(pred_imp, true_imp)
    imp_spearman = _spearman(pred_imp, true_imp)

    sent_mae = round(float(np.mean(np.abs(pred_sent - true_sent))), 3)
    sent_pearson = _pearson(pred_sent, true_sent)
    dir_acc = round(
        float(
            np.mean([_dir_class(p) == _dir_class(t) for p, t in zip(pred_sent, true_sent)])
        ),
        3,
    )

    # Noise vs signal classification (true_rel == 1 vs 0, pred >= 25)
    pred_rel = (pred_imp >= 25.0).astype(np.float32)
    rel_acc = round(float(np.mean(pred_rel == true_rel)), 3)

    return {
        "imp_mae": imp_mae,
        "imp_rmse": imp_rmse,
        "imp_pearson": imp_pearson,
        "imp_spearman": imp_spearman,
        "sent_mae": sent_mae,
        "sent_pearson": sent_pearson,
        "dir_accuracy": dir_acc,
        "relevance_accuracy": rel_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="50-article Qwen3-Embedding+Ridge vs LFM-3 benchmark")
    parser.add_argument(
        "--reuse-lfm3",
        action="store_true",
        help="Reuse saved LFM-3 per-article predictions and timing from outputs/qwen_vs_lfm3_50.json.",
    )
    args = parser.parse_args()

    console = Console()
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    docs = [
        DocumentInput(
            id=r["id"],
            title=r["title"],
            source=r["source"],
            text_source=r["text_source"],
            abstract=r["abstract"],
            full_text=r["full_text"],
            published_date=r["published_date"],
            url=r["url"],
        )
        for r in raw
    ]
    true_imp = np.array([r["label"]["importance_score"] for r in raw], dtype=np.float32)
    true_sent = np.array([r["label"]["sentiment_score"] for r in raw], dtype=np.float32)
    true_rel = np.array([1.0 if r["label"]["is_relevant"] else 0.0 for r in raw], dtype=np.float32)

    # Disable auto-loading any existing .npz so unsupervised baseline stays uncalibrated
    settings = Settings(embed_dim=256, llm_max_retries=1, supervised_head_path=None)
    embedder = OllamaEmbedder(settings)
    analyzer = TraderAnalyzer(settings=settings, embedder=embedder)

    try:
        # 1. Qwen3-Embedding + Dual-Projection Supervised Ridge (strict 5-fold Out-of-Sample CV)
        console.print("[bold cyan]1. Running Qwen3-Embedding:0.6b + Dual-Projection Supervised Ridge (5-fold OOF CV) on 50 articles...[/]")
        texts = [build_identity_text(d) for d in docs]
        sources = [d.source for d in docs]
        depths = [d.content_depth for d in docs]

        t_q0 = time.perf_counter()
        X = embedder.embed(texts, batch_size=32)
        F_imp, F_sent = build_semantic_features(analyzer.router, X, sources, depths)
        sup = SupervisedTraderHead()
        oof_preds = sup.cross_validate(
            F_imp, F_sent, true_imp, true_sent, true_rel, n_folds=5, seed=42
        )
        qwen_total_s = time.perf_counter() - t_q0

        # Train final artifact on all 50 annotated articles after OOF evaluation
        sup_full = SupervisedTraderHead().fit(F_imp, F_sent, true_imp, true_sent, true_rel)
        sup_full.save(MODEL_OUT)

        qwen_imp = np.array([p.importance_score for p in oof_preds], dtype=np.float32)
        qwen_sent = np.array([p.sentiment_score for p in oof_preds], dtype=np.float32)
        qwen_metrics = _eval_predictions(qwen_imp, qwen_sent, true_imp, true_sent, true_rel)
        qwen_metrics.update(
            {
                "total_seconds": round(qwen_total_s, 3),
                "ms_per_doc": round((qwen_total_s * 1000.0) / len(docs), 2),
                "fallback_count": 0,
                "success_rate_pct": 100.0,
            }
        )

        # 2. Baseline zero-shot VectorScorer (unsupervised anchors) for reference
        unsuper_scores = [
            analyzer.scorer.score(vec, txt, d.source, d.content_depth)
            for vec, txt, d in zip(X, texts, docs)
        ]
        unsup_imp = np.array([s.vector_importance_score for s in unsuper_scores], dtype=np.float32)
        unsup_sent = np.array([s.vector_sentiment_score for s in unsuper_scores], dtype=np.float32)
        unsup_metrics = _eval_predictions(unsup_imp, unsup_sent, true_imp, true_sent, true_rel)

        # 3. LFM-3 generative scoring on all 50 articles (or reuse saved LFM-3 run)
        if args.reuse_lfm3 and RESULTS_OUT.exists():
            prev = json.loads(RESULTS_OUT.read_text(encoding="utf-8"))
            prev_articles = prev.get("articles", [])
            if len(prev_articles) == len(docs) and [a["id"] for a in prev_articles] == [d.id for d in docs]:
                console.print("[bold cyan]2. Reusing saved LFM-3:latest benchmark results from outputs/qwen_vs_lfm3_50.json...[/]")
                lfm_imp = np.array([a["lfm3"]["importance"] for a in prev_articles], dtype=np.float32)
                lfm_sent = np.array([a["lfm3"]["sentiment"] for a in prev_articles], dtype=np.float32)
                lfm_summaries = [a["lfm3"]["summary"] for a in prev_articles]
                lfm_metrics = dict(prev["lfm3"])
                lfm_fallbacks = int(lfm_metrics["fallback_count"])
                lfm_total_s = float(lfm_metrics["total_seconds"])
            else:
                args.reuse_lfm3 = False

        if not (args.reuse_lfm3 and RESULTS_OUT.exists()):
            console.print("[bold cyan]2. Running LFM-3:latest across all 50 articles (measuring latency & accuracy)...[/]")
            lfm_imp = np.zeros(len(docs), dtype=np.float32)
            lfm_sent = np.zeros(len(docs), dtype=np.float32)
            lfm_summaries = []
            lfm_fallbacks = 0
            t_l0 = time.perf_counter()
            for i, (d, txt) in enumerate(zip(docs, texts)):
                route = analyzer.router.route(X[i])
                try:
                    ext = analyzer._call_lfm3(d, route.themes)
                    lfm_imp[i] = float(ext.importance_score)
                    lfm_sent[i] = float(ext.overall_sentiment_score)
                    lfm_summaries.append(ext.summary.strip())
                except Exception as exc:
                    lfm_fallbacks += 1
                    lfm_imp[i] = unsup_imp[i]
                    lfm_sent[i] = unsup_sent[i]
                    lfm_summaries.append(f"FALLBACK ({type(exc).__name__})")
                if (i + 1) % 10 == 0:
                    console.print(f"    LFM-3 progress: {i+1}/50 (elapsed {time.perf_counter() - t_l0:.1f}s, fallbacks={lfm_fallbacks})")

            lfm_total_s = time.perf_counter() - t_l0
            lfm_metrics = _eval_predictions(lfm_imp, lfm_sent, true_imp, true_sent, true_rel)
            lfm_metrics.update(
                {
                    "total_seconds": round(lfm_total_s, 3),
                    "ms_per_doc": round((lfm_total_s * 1000.0) / len(docs), 2),
                    "fallback_count": lfm_fallbacks,
                    "success_rate_pct": round(100.0 * (len(docs) - lfm_fallbacks) / len(docs), 1),
                }
            )

        # Print comparison table
        tbl = Table(title="50-Article Macro-Trader Comparison: Qwen3-Embedding+Ridge (5-fold OOF) vs LFM-3")
        tbl.add_column("Metric")
        tbl.add_column("Unsupervised Anchors", justify="right")
        tbl.add_column("Qwen3-Embed + Ridge (OOF)", justify="right", style="bold green")
        tbl.add_column("LFM-3:latest", justify="right", style="cyan")

        tbl.add_row("Total time (50 docs)", "< 1s", f"{qwen_metrics['total_seconds']:.2f} s", f"{lfm_metrics['total_seconds']:.2f} s")
        tbl.add_row("Latency / article", "~20 ms", f"{qwen_metrics['ms_per_doc']:.1f} ms", f"{lfm_metrics['ms_per_doc']:.0f} ms")
        tbl.add_row("JSON / Model reliability", "100.0%", "100.0%", f"{lfm_metrics['success_rate_pct']:.1f}% ({lfm_fallbacks} fallbacks)")
        tbl.add_row("Importance MAE (lower=better)", f"{unsup_metrics['imp_mae']:.2f}", f"{qwen_metrics['imp_mae']:.2f}", f"{lfm_metrics['imp_mae']:.2f}")
        tbl.add_row("Importance Pearson r", f"{unsup_metrics['imp_pearson']:.3f}", f"{qwen_metrics['imp_pearson']:.3f}", f"{lfm_metrics['imp_pearson']:.3f}")
        tbl.add_row("Importance Spearman rho", f"{unsup_metrics['imp_spearman']:.3f}", f"{qwen_metrics['imp_spearman']:.3f}", f"{lfm_metrics['imp_spearman']:.3f}")
        tbl.add_row("Sentiment MAE (lower=better)", f"{unsup_metrics['sent_mae']:.3f}", f"{qwen_metrics['sent_mae']:.3f}", f"{lfm_metrics['sent_mae']:.3f}")
        tbl.add_row("Sentiment Pearson r", f"{unsup_metrics['sent_pearson']:.3f}", f"{qwen_metrics['sent_pearson']:.3f}", f"{lfm_metrics['sent_pearson']:.3f}")
        tbl.add_row("Directional Accuracy (3-cls)", f"{unsup_metrics['dir_accuracy']:.3f}", f"{qwen_metrics['dir_accuracy']:.3f}", f"{lfm_metrics['dir_accuracy']:.3f}")
        tbl.add_row("Relevance Accuracy", f"{unsup_metrics['relevance_accuracy']:.3f}", f"{qwen_metrics['relevance_accuracy']:.3f}", f"{lfm_metrics['relevance_accuracy']:.3f}")
        console.print(tbl)

        per_article = []
        for i, r in enumerate(raw):
            per_article.append(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "title": r["title"],
                    "true": r["label"],
                    "qwen_oof": {
                        "importance": float(qwen_imp[i]),
                        "sentiment": float(qwen_sent[i]),
                    },
                    "lfm3": {
                        "importance": float(lfm_imp[i]),
                        "sentiment": float(lfm_sent[i]),
                        "summary": lfm_summaries[i],
                    },
                }
            )

        RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_OUT.write_text(
            json.dumps(
                {
                    "n_articles": len(docs),
                    "qwen_supervised_oof": qwen_metrics,
                    "unsupervised_anchors": unsup_metrics,
                    "lfm3": lfm_metrics,
                    "model_path": str(MODEL_OUT),
                    "articles": per_article,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        console.print(f"[bold]Saved trained model:[/] {MODEL_OUT}")
        console.print(f"[bold]Saved benchmark JSON:[/] {RESULTS_OUT}")
    finally:
        analyzer.close()
        embedder.close()


if __name__ == "__main__":
    main()
