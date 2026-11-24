"""Dark-mode institutional HTML dashboard generator for V1 & V2 results."""

from __future__ import annotations

import html
from pathlib import Path

from .schemas import (
    DocumentAnalysis,
    MarketSentimentAggregate,
    PaperClassification,
    PaperCorpusSummary,
)


def _badge_direction(direction: str) -> str:
    colors = {
        "bullish": ("#10b981", "rgba(16,185,129,0.14)", "▲ BULLISH"),
        "bearish": ("#ef4444", "rgba(239,68,68,0.14)", "▼ BEARISH"),
        "mixed": ("#f59e0b", "rgba(245,158,11,0.14)", "◆ MIXED"),
        "neutral": ("#94a3b8", "rgba(148,163,184,0.14)", "• NEUTRAL"),
    }
    fg, bg, label = colors.get(direction, colors["neutral"])
    return f'<span class="pill" style="color:{fg};background:{bg};border:1px solid {fg}33">{label}</span>'


def _badge_tier(a: DocumentAnalysis) -> str:
    if a.analysis_tier == "lfm3_enriched":
        return '<span class="tag tag-llm">LFM3 TOP-K</span>'
    if a.analysis_tier == "noise_filtered" or not a.is_financial_relevant:
        return '<span class="tag tag-skip">NOISE GATE</span>'
    return '<span class="tag tag-vec">VECTOR ONLY</span>'


def render_html_report(
    analyses: list[DocumentAnalysis],
    market: MarketSentimentAggregate,
    benchmark: dict,
    output_path: str | Path,
    comparison: dict | None = None,
) -> Path:
    """Render a single-file HTML report of document rankings, market sentiment, and V1/V2 metrics."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    zone_cards = "".join(
        f"""
        <div class="mini-card">
          <div class="mini-head">
            <span class="mono bold">{html.escape(z.zone)}</span>
            {_badge_direction(z.label)}
          </div>
          <div class="mini-val mono">{z.weighted_sentiment:+.3f}</div>
          <div class="muted">{z.doc_count} docs · weight {z.total_weight:.0f}</div>
        </div>
        """
        for z in market.by_zone
    )

    asset_rows = "".join(
        f"""
        <tr>
          <td class="mono bold">{html.escape(a.asset)}</td>
          <td class="muted">{html.escape(a.asset_class)}</td>
          <td>{_badge_direction(a.direction)}</td>
          <td class="mono">{a.weighted_score:+.3f}</td>
          <td class="mono">{a.avg_conviction:.2f}</td>
          <td class="mono">{a.mentions}</td>
        </tr>
        """
        for a in market.by_asset[:12]
    )

    cmp_section = ""
    if comparison and comparison.get("v1_available"):
        c1, c2 = comparison["v1"], comparison["v2"]
        cmp_section = f"""
        <h2>V1 vs V2 Engine Comparison</h2>
        <table>
          <thead><tr><th>Metric</th><th>V1 (Baseline)</th><th>V2 (Optimized)</th></tr></thead>
          <tbody>
            <tr><td>Documents tested</td><td class="mono">{c1['docs_tested']}</td><td class="mono">{c2['docs_tested']}</td></tr>
            <tr><td>Embedding dim &amp; persistence</td><td class="mono">{c1['embed_dim']}d · {c1['persisted_format']}</td><td class="mono">{c2['embed_dim']}d · {c2['persisted_format']}</td></tr>
            <tr><td>Storage / 10k chunks</td><td class="mono">{c1['bytes_per_10k_docs']/1024/1024:.2f} MB</td><td class="mono">{c2['bytes_per_10k_docs']/1024/1024:.2f} MB</td></tr>
            <tr><td>LFM3 LLM call rate</td><td class="mono">{c1['llm_calls']}/{c1['docs_tested']} ({c1['llm_call_rate_pct']}%)</td><td class="mono">{c2['llm_calls']}/{c2['docs_tested']} ({c2['llm_call_rate_pct']}%)</td></tr>
            <tr><td>LFM3 GPU seconds</td><td class="mono">{c1['llm_gpu_seconds']:.2f}s</td><td class="mono">{c2['llm_gpu_seconds']:.2f}s</td></tr>
            <tr><td>LFM3 JSON success rate</td><td class="mono">{c1['llm_json_success_pct']:.1f}%</td><td class="mono">{c2['llm_json_success_pct']:.1f}%</td></tr>
            <tr><td>Noise filtered (0 LLM)</td><td class="mono">{c1['noise_filtered']}</td><td class="mono">{c2['noise_filtered']}</td></tr>
            <tr><td>Hybrid Retrieval (R@1 / MRR)</td><td class="mono">{c1['hybrid_recall_at_1']:.3f} / {c1['hybrid_mrr']:.3f}</td><td class="mono">{c2['hybrid_recall_at_1']:.3f} / {c2['hybrid_mrr']:.3f}</td></tr>
          </tbody>
        </table>
        """

    doc_rows = []
    for a in analyses:
        imp_color = "#10b981" if a.importance_score >= 70 else ("#38bdf8" if a.importance_score >= 45 else "#64748b")
        depth_badge = (
            '<span class="tag tag-full">FULL TEXT</span>'
            if a.content_depth == "full_text"
            else '<span class="tag tag-snip">SNIPPET ONLY</span>'
        )
        tier_badge = _badge_tier(a)
        themes_html = " ".join(f'<span class="theme">{html.escape(t)}</span>' for t in a.themes)
        zones_html = " ".join(f'<span class="zone">{html.escape(z)}</span>' for z in a.monetary_zones)
        assets_html = "".join(
            f'<div class="asset-item">{_badge_direction(it.direction)} '
            f'<span class="mono bold">{html.escape(it.asset)}</span> '
            f'<span class="muted">({html.escape(it.asset_class)}, conv {it.conviction:.2f}) — {html.escape(it.rationale)}</span></div>'
            for it in a.assets
        )
        old_cmp = (
            f"Old DB: impact={a.existing_impact_score if a.existing_impact_score is not None else '—'}, "
            f"FinBERT={a.existing_sentiment or '—'}"
        )
        doc_rows.append(
            f"""
            <div class="doc-card {'doc-noise' if not a.is_financial_relevant else ''}">
              <div class="doc-top">
                <div class="score-box">
                  <div class="score-num mono" style="color:{imp_color}">{a.importance_score:.0f}</div>
                  <div class="score-lbl">IMP / 100</div>
                  <div class="bar-bg"><div class="bar-fill" style="width:{a.importance_score:.0f}%;background:{imp_color}"></div></div>
                </div>
                <div class="doc-main">
                  <div class="doc-meta">
                    <span class="source">{html.escape(a.source)}</span>
                    {depth_badge}{tier_badge}
                    <span class="muted mono">{html.escape(a.published_date or 'undated')}</span>
                    <span class="muted mono">· Rel {a.semantic_relevance_score:.1f}</span>
                    <span class="muted mono">· {old_cmp}</span>
                  </div>
                  <h3>{html.escape(a.title)}</h3>
                  <p class="summary">{html.escape(a.summary)}</p>
                  <div class="tag-row">
                    {_badge_direction(a.overall_sentiment_label)}
                    <span class="mono muted">({a.overall_sentiment_score:+.2f})</span>
                    {zones_html}
                    {themes_html}
                  </div>
                  {f'<div class="assets-list">{assets_html}</div>' if assets_html else ''}
                </div>
              </div>
            </div>
            """
        )

    ret = benchmark.get("retrieval", {})
    bench_rows = "".join(
        f"""
        <tr>
          <td class="mono bold">{html.escape(mode)}</td>
          <td class="mono">{vals['recall_at_1']:.3f}</td>
          <td class="mono">{vals['recall_at_3']:.3f}</td>
          <td class="mono">{vals['recall_at_5']:.3f}</td>
          <td class="mono">{vals['mrr']:.3f}</td>
        </tr>
        """
        for mode, vals in ret.items()
    )
    sb = benchmark.get("storage_bytes", {})
    llm_docs = [a for a in analyses if not a.skipped_llm]
    avg_llm = sum(a.llm_ms for a in llm_docs) / max(1, len(llm_docs))

    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>embedding_prop V2 — Trader Research Intelligence</title>
<style>
  :root {{ --bg:#0b0f17; --card:#121826; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif; line-height:1.45; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1,h2,h3 {{ margin:0 0 10px 0; font-weight:600; }}
  h1 {{ font-size:22px; }}
  h2 {{ font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:28px 0 12px 0; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .bold {{ font-weight:700; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .top-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:16px; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .stat-val {{ font-size:24px; font-weight:700; margin:4px 0; }}
  .zones-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(175px,1fr)); gap:10px; }}
  .mini-card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .mini-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .mini-val {{ font-size:18px; font-weight:700; margin:6px 0 2px 0; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:8px; overflow:hidden; }}
  th,td {{ text-align:left; padding:10px 12px; border-bottom:1px solid var(--border); font-size:13px; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; letter-spacing:0.04em; }}
  .doc-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:12px; }}
  .doc-noise {{ opacity:0.62; border-style:dashed; }}
  .doc-top {{ display:flex; gap:18px; align-items:flex-start; }}
  .score-box {{ width:86px; flex-shrink:0; text-align:center; background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px 8px; }}
  .score-num {{ font-size:26px; font-weight:700; }}
  .score-lbl {{ font-size:10px; color:var(--muted); margin-bottom:6px; }}
  .bar-bg {{ height:5px; background:#1e293b; border-radius:3px; overflow:hidden; }}
  .bar-fill {{ height:100%; }}
  .doc-main {{ flex:1; min-width:0; }}
  .doc-meta {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }}
  .source {{ font-weight:600; color:#38bdf8; font-size:12px; }}
  .tag {{ font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; }}
  .tag-full {{ background:#064e3b; color:#6ee7b7; }}
  .tag-snip {{ background:#451a03; color:#fcd34d; }}
  .tag-skip {{ background:#3f1d2b; color:#fda4af; }}
  .tag-llm {{ background:#1e3a8a; color:#93c5fd; }}
  .tag-vec {{ background:#1e293b; color:#cbd5e1; }}
  .summary {{ margin:6px 0 10px 0; color:#cbd5e1; font-size:13.5px; }}
  .tag-row {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .zone {{ background:#1e293b; color:#e2e8f0; padding:2px 7px; border-radius:4px; font-size:11px; font-family:monospace; }}
  .theme {{ background:#0f172a; border:1px solid #334155; color:#93c5fd; padding:2px 7px; border-radius:4px; font-size:11px; }}
  .assets-list {{ margin-top:10px; padding-top:10px; border-top:1px solid var(--border); display:grid; gap:6px; }}
  .asset-item {{ font-size:12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>embedding_prop V2 — Vector-First Engine + Selective Top-K LFM3</h1>
  <div class="muted">Embedder: qwen3-embedding:0.6b ({benchmark.get('embed_dim', 256)}d MRL int8) + BM25 · Enricher: lfm3:latest (Top-{len(llm_docs)} only)</div>

  <div class="top-grid">
    <div class="stat-card">
      <div class="muted">GLOBAL SENTIMENT</div>
      <div class="stat-val mono">{market.global_weighted_sentiment:+.3f}</div>
      {_badge_direction(market.global_label)}
    </div>
    <div class="stat-card">
      <div class="muted">TRIAGE / ENERGY GATE</div>
      <div class="stat-val mono">{market.relevant_docs} / {market.total_docs}</div>
      <div class="muted">{len(llm_docs)} LFM3 calls · {market.skipped_noise_docs} noise filtered</div>
    </div>
    <div class="stat-card">
      <div class="muted">LATENCY (M5 LOCAL)</div>
      <div class="stat-val mono">{benchmark.get('avg_embed_ms_per_chunk', 0):.1f} ms</div>
      <div class="muted">per chunk embed · avg LFM3 {avg_llm:.0f} ms</div>
    </div>
    <div class="stat-card">
      <div class="muted">INDEX FOOTPRINT</div>
      <div class="stat-val mono">{sb.get('int8', 0) / 1024:.1f} KB</div>
      <div class="muted">int8 ({sb.get('float32', 0) / 1024:.1f} KB f32) · cos fidelity {benchmark.get('int8_cosine_fidelity', 0):.5f}</div>
    </div>
  </div>

  {cmp_section}

  <h2>Sentiment by Monetary Zone</h2>
  <div class="zones-grid">{zone_cards}</div>

  <h2>Impacted Assets Rollup (Top-K LFM3 Enriched)</h2>
  <table>
    <thead><tr><th>Asset</th><th>Class</th><th>Direction</th><th>Weighted Score</th><th>Avg Conviction</th><th>Mentions</th></tr></thead>
    <tbody>{asset_rows}</tbody>
  </table>

  <h2>Ranked Research &amp; News Feed (0–100 Importance)</h2>
  {''.join(doc_rows)}

  <h2>Bilingual FR/EN Retrieval Benchmark ({benchmark.get('query_count', 0)} queries / {benchmark.get('corpus_docs', 0)} docs)</h2>
  <table>
    <thead><tr><th>Mode</th><th>Recall@1</th><th>Recall@3</th><th>Recall@5</th><th>MRR</th></tr></thead>
    <tbody>{bench_rows}</tbody>
  </table>
</div>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")
    return out


def render_dual_html_report(
    news_analyses: list[DocumentAnalysis],
    market: MarketSentimentAggregate,
    paper_results: list[PaperClassification],
    paper_summary: PaperCorpusSummary,
    timing: dict,
    output_path: str | Path,
) -> Path:
    """Render a clean dual-track HTML dashboard separating Market News & Quant Papers."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    zone_cards = "".join(
        f"""
        <div class="mini-card">
          <div class="mini-head"><span class="mono bold">{html.escape(z.zone)}</span>{_badge_direction(z.label)}</div>
          <div class="mini-val mono">{z.weighted_sentiment:+.3f}</div>
          <div class="muted">{z.doc_count} news · weight {z.total_weight:.0f}</div>
        </div>
        """
        for z in market.by_zone
    )

    asset_rows = "".join(
        f"""
        <tr>
          <td class="mono bold">{html.escape(a.asset)}</td>
          <td class="muted">{html.escape(a.asset_class)}</td>
          <td>{_badge_direction(a.direction)}</td>
          <td class="mono">{a.weighted_score:+.3f}</td>
          <td class="mono">{a.avg_conviction:.2f}</td>
          <td class="mono">{a.mentions}</td>
        </tr>
        """
        for a in market.by_asset[:10]
    )

    news_cards = []
    for a in news_analyses:
        imp_color = "#10b981" if a.importance_score >= 70 else ("#38bdf8" if a.importance_score >= 45 else "#64748b")
        depth = '<span class="tag tag-full">FULL TEXT</span>' if a.content_depth == "full_text" else '<span class="tag tag-snip">SNIPPET</span>'
        assets_html = "".join(
            f'<div class="asset-item">{_badge_direction(x.direction)} <span class="mono bold">{html.escape(x.asset)}</span> '
            f'<span class="muted">({html.escape(x.asset_class)}, conv {x.conviction:.2f}) — {html.escape(x.rationale)}</span></div>'
            for x in a.assets
        )
        news_cards.append(
            f"""
            <div class="doc-card {'doc-noise' if not a.is_financial_relevant else ''}">
              <div class="doc-top">
                <div class="score-box"><div class="score-num mono" style="color:{imp_color}">{a.importance_score:.0f}</div><div class="score-lbl">IMP / 100</div></div>
                <div class="doc-main">
                  <div class="doc-meta"><span class="source">{html.escape(a.source)}</span>{depth}{_badge_tier(a)}<span class="muted mono">{html.escape(a.published_date or 'undated')}</span></div>
                  <h3>{html.escape(a.title)}</h3>
                  <p class="summary">{html.escape(a.summary)}</p>
                  <div class="tag-row">{_badge_direction(a.overall_sentiment_label)} <span class="mono muted">({a.overall_sentiment_score:+.2f})</span> {' '.join(f'<span class="zone">{html.escape(z)}</span>' for z in a.monetary_zones)}</div>
                  {f'<div class="assets-list">{assets_html}</div>' if assets_html else ''}
                </div>
              </div>
            </div>
            """
        )

    fam_rows = "".join(
        f"""
        <tr>
          <td class="bold">{html.escape(f.family)}</td>
          <td class="mono">{f.paper_count}</td>
          <td class="mono">{f.avg_applicability:.1f}/100</td>
          <td class="muted">{html.escape(' · '.join(f.top_titles[:2]))}</td>
        </tr>
        """
        for f in paper_summary.by_family
    )

    concept_pills = " ".join(
        f'<span class="theme">{html.escape(c)} <strong class="mono">({n})</strong></span>'
        for c, n in paper_summary.top_concepts
    )

    paper_cards = []
    for p in paper_results:
        app_color = "#a78bfa" if p.trading_applicability_score >= 65 else ("#38bdf8" if p.trading_applicability_score >= 45 else "#64748b")
        fams = " ".join(f'<span class="zone">{html.escape(f.family)} ({f.score:.2f})</span>' for f in p.strategy_families)
        cons = " ".join(f'<span class="theme">{html.escape(c)}</span>' for c in p.quant_concepts)
        tier = '<span class="tag tag-llm">LFM3 TOP-K</span>' if p.analysis_tier == "lfm3_enriched" else ('<span class="tag tag-skip">NOISE GATE</span>' if not p.is_quant_relevant else '<span class="tag tag-vec">VECTOR TAXONOMY</span>')
        detail_html = ""
        if p.analysis_tier == "lfm3_enriched":
            detail_html = (
                f"<div class='assets-list'>"
                f"<div><strong>Question:</strong> {html.escape(p.research_question)}</div>"
                f"<div><strong>Méthode:</strong> {html.escape(p.methodology_summary)}</div>"
                f"<div><strong>Takeaway Trading:</strong> {html.escape(p.trading_takeaway)}</div>"
                f"</div>"
            )
        else:
            detail_html = f"<p class='summary'>{html.escape(p.research_question)}</p>"
        paper_cards.append(
            f"""
            <div class="doc-card {'doc-noise' if not p.is_quant_relevant else ''}">
              <div class="doc-top">
                <div class="score-box"><div class="score-num mono" style="color:{app_color}">{p.trading_applicability_score:.0f}</div><div class="score-lbl">QUANT / 100</div></div>
                <div class="doc-main">
                  <div class="doc-meta"><span class="source">{html.escape(p.source)}</span>{tier}<span class="tag tag-vec">{html.escape(p.methodology_type.upper())}</span><span class="muted mono">Rel {p.relevance_score:.1f}</span></div>
                  <h3>{html.escape(p.title)}</h3>
                  {detail_html}
                  <div class="tag-row">{fams} {cons}</div>
                </div>
              </div>
            </div>
            """
        )

    page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>embedding_prop V3 — Dual Engine (Market News + Quant Papers)</title>
<style>
  :root {{ --bg:#0b0f17; --card:#121826; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif; line-height:1.45; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1,h2,h3 {{ margin:0 0 10px 0; font-weight:600; }}
  h1 {{ font-size:22px; }}
  h2 {{ font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:28px 0 12px 0; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .bold {{ font-weight:700; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .top-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-top:16px; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .stat-val {{ font-size:24px; font-weight:700; margin:4px 0; }}
  .zones-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(175px,1fr)); gap:10px; }}
  .mini-card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .mini-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .mini-val {{ font-size:18px; font-weight:700; margin:6px 0 2px 0; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:8px; overflow:hidden; }}
  th,td {{ text-align:left; padding:10px 12px; border-bottom:1px solid var(--border); font-size:13px; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.05em; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; }}
  .doc-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:12px; }}
  .doc-noise {{ opacity:0.58; border-style:dashed; }}
  .doc-top {{ display:flex; gap:18px; align-items:flex-start; }}
  .score-box {{ width:86px; flex-shrink:0; text-align:center; background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:10px 8px; }}
  .score-num {{ font-size:26px; font-weight:700; }}
  .score-lbl {{ font-size:10px; color:var(--muted); }}
  .doc-main {{ flex:1; min-width:0; }}
  .doc-meta {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }}
  .source {{ font-weight:600; color:#38bdf8; font-size:12px; }}
  .tag {{ font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; }}
  .tag-full {{ background:#064e3b; color:#6ee7b7; }}
  .tag-snip {{ background:#451a03; color:#fcd34d; }}
  .tag-skip {{ background:#3f1d2b; color:#fda4af; }}
  .tag-llm {{ background:#1e3a8a; color:#93c5fd; }}
  .tag-vec {{ background:#1e293b; color:#cbd5e1; }}
  .summary {{ margin:6px 0 10px 0; color:#cbd5e1; font-size:13.5px; }}
  .tag-row {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
  .zone {{ background:#1e293b; color:#e2e8f0; padding:2px 7px; border-radius:4px; font-size:11px; font-family:monospace; }}
  .theme {{ background:#0f172a; border:1px solid #334155; color:#93c5fd; padding:2px 7px; border-radius:4px; font-size:11px; }}
  .assets-list {{ margin-top:10px; padding-top:10px; border-top:1px solid var(--border); display:grid; gap:6px; font-size:12.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>embedding_prop V3 — Architecture Dual-Track (1 Backbone · 2 Moteurs Spécialisés)</h1>
  <div class="muted">Backbone partagé : qwen3-embedding:0.6b (256d int8, 1.0 Go GPU) · Track A : MarketNewsEngine · Track B : QuantPaperEngine</div>

  <div class="top-grid">
    <div class="stat-card">
      <div class="muted">SENTIMENT MARCHÉ (NEWS ONLY)</div>
      <div class="stat-val mono">{market.global_weighted_sentiment:+.3f}</div>
      {_badge_direction(market.global_label)}
    </div>
    <div class="stat-card">
      <div class="muted">TRACK A — MARKET NEWS</div>
      <div class="stat-val mono">{market.relevant_docs} / {market.total_docs}</div>
      <div class="muted">Index int8 : {timing.get('news_index_kb', 0):.1f} Ko</div>
    </div>
    <div class="stat-card">
      <div class="muted">TRACK B — QUANT PAPERS</div>
      <div class="stat-val mono">{paper_summary.relevant_papers} / {paper_summary.total_papers}</div>
      <div class="muted">{paper_summary.skipped_noise_papers} hors-sujet filtrés · {timing.get('papers_index_kb', 0):.1f} Ko</div>
    </div>
    <div class="stat-card">
      <div class="muted">TEMPS TOTAL (50 DOCS)</div>
      <div class="stat-val mono">{timing.get('total_wall_seconds', 0):.1f} s</div>
      <div class="muted">Embeddings : {timing.get('embed_seconds', 0):.2f} s</div>
    </div>
  </div>

  <h2>Track A — Sentiment par Zone Monétaire (News uniquement)</h2>
  <div class="zones-grid">{zone_cards}</div>

  <h2>Track A — Actifs Impactés (Top-K News)</h2>
  <table><thead><tr><th>Asset</th><th>Classe</th><th>Direction</th><th>Score</th><th>Conviction</th><th>Mentions</th></tr></thead><tbody>{asset_rows}</tbody></table>

  <h2>Track A — Flux News Classé ({len(news_analyses)} articles)</h2>
  {''.join(news_cards)}

  <h2>Track B — Radar des Familles de Stratégies Quantitatives ({paper_summary.relevant_papers} papers)</h2>
  <table><thead><tr><th>Famille de stratégie</th><th>Papers</th><th>Applicabilité moy.</th><th>Exemples</th></tr></thead><tbody>{fam_rows}</tbody></table>

  <h2>Track B — Notions Quantitatives Détectées</h2>
  <div class="tag-row">{concept_pills}</div>

  <h2>Track B — Papers Classés par Applicabilité Trading ({len(paper_results)} papers)</h2>
  {''.join(paper_cards)}
</div>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")
    return out

