"""Build the 50-article Macro-Trader Golden Dataset from Research Platform (`research.db`).

Each of the 50 real articles is graded using a consistent cross-asset macro trader &
investor rubric (`importance_score` 0-100, `sentiment_score` -1..1, `is_relevant`,
and `trader_rationale`), then saved to `datasets/trader_golden_50.json`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from urllib.parse import quote

DEFAULT_DB = "/Users/leolombardini/Projets/Research Platform/research.db"
OUT_PATH = Path(__file__).resolve().parents[1] / "datasets" / "trader_golden_50.json"

# Explicit macro-economic trader & investor annotations keyed by exact paper UUID.
TRADER_GRADES: dict[str, tuple[float, float, bool, str]] = {
    "ce4b3332-182a-42c9-9cc3-05446ad1f007": (30.0, -0.15, True, "ETF structural critique (SCHD/VYM); minor income-investing nuance, low macro impact."),
    "ba0bc607-4955-4134-bd0a-839f4ba9d1c3": (92.0, -0.65, True, "Hawkish ECB Governing Council signal: rates must rise further -> bearish EU duration/risk, bullish EUR."),
    "4483324b-f3c1-4e23-84d8-bde446ca73d9": (88.0, -0.70, True, "US Section 301 tariff threat on industrial overcapacity -> stagflationary/trade-war risk-off."),
    "216da142-d45e-4960-95fe-51feb3186a2c": (10.0, 0.00, False, "Retail personal finance tax tip (Roth IRA); zero institutional trading signal."),
    "b563ccb4-a6ce-4d07-8723-5ccbdbb6b06a": (55.0, 0.55, True, "US discretionary retail bellwether beat (+6.1% comps, guidance hike) -> positive US consumer read-through."),
    "0097aec5-935c-4b99-8f69-a206362b7b27": (76.0, 0.50, True, "Macro wealth-effect channel: Nvidia rally supporting US household consumption and growth."),
    "d5571da0-b137-4102-baa7-842df6aa197f": (62.0, -0.45, True, "Low-income US consumer stress indicator (food bank demand > pandemic) -> cautious growth signal."),
    "6876aa90-bd40-47b2-ae36-7428e3ab6c6e": (60.0, -0.55, True, "Contrarian macro investor warns S&P 500 could fall 33% and bearish AI valuations despite NVDA trade."),
    "95dd296e-79fe-424d-9da4-5c4de54a3ca0": (5.0, 0.00, False, "Local Iowa court/military ruling; non-financial noise."),
    "6782e272-1f0d-48d7-96f2-8ef20cd6ce82": (68.0, -0.55, True, "Soft-commodity supply shock: largest Arabica coffee stockpile jump since 1998 -> bearish coffee futures."),
    "7d52ab20-a274-41cc-a40b-790ba31e05c5": (28.0, -0.25, True, "Clean-energy ETF index construction critique (TAN/FAN); minor thematic insight."),
    "fc89c205-c6a0-4dec-b409-922791773a7b": (42.0, 0.00, True, "Single-stock industrial (Snap-on): strong margins offset by slowing growth -> neutral."),
    "14e95543-83dd-4ba7-8d1f-5016e252c229": (44.0, 0.50, True, "Broker PT raise on CrowdStrike strong results -> positive cybersecurity sentiment."),
    "5b9776f8-8027-43d3-9463-99fd42ab9fe0": (35.0, -0.35, True, "Routine PT cut on Zoom -> mild negative single-stock tech read."),
    "c771c79c-d682-41b8-8ab4-b7e68a96c16c": (32.0, 0.35, True, "Small-cap biotech overweight initiation (Bambusa); low cross-asset relevance."),
    "955e4a10-f0e1-4efa-9c8a-7c443b569826": (36.0, 0.40, True, "Routine Agilent PT raise to $208 on growth outlook -> mild positive healthcare."),
    "e9e4ea0e-4b9e-4764-a82a-c9d0e6889a46": (52.0, -0.50, True, "Middle East geopolitical escalation -> mild risk-off/energy tail premium awareness."),
    "59a0e6c6-d7ab-4e08-bb3b-e2f8b7643efd": (52.0, 0.65, True, "Dollar Tree earnings beat & raised outlook -> positive value-retail signal."),
    "625cfe1a-ec45-4052-b2b6-bdc765b9339e": (45.0, 0.50, True, "J.P. Morgan bullish on Elia / German regulated grid returns -> positive EU utilities/capex."),
    "fbb47283-a779-48b7-8f74-5216e7c61230": (34.0, 0.35, True, "Small-cap Ituran minor EPS beat ($0.02); limited broader significance."),
    "0b741f96-659e-4c39-bb6a-53775ff9c95a": (48.0, 0.55, True, "Dollar Tree annual profit forecast hike -> constructive consumer/retail margin read."),
    "a7c4df1d-82ed-4996-9dc3-ffdf7f2c1229": (40.0, 0.55, True, "Single-stock health insurer thesis (OSCR); moderate equity relevance."),
    "c1e3b96f-c315-4efb-b7f6-38a808f54d1d": (46.0, 0.25, True, "Private credit / BDC yield analysis (CGBD 14% yield); moderate credit-income insight."),
    "34c0cb9c-c30d-465c-9f72-b9ddb73cc831": (58.0, 0.45, True, "Retail flow positioning & Nvidia +31% surge -> strong risk-on positioning signal (crowding watch)."),
    "952790e3-c558-4df7-a4c7-e4e27286453c": (78.0, -0.65, True, "Major China political instability (4th Politburo probe) -> risk-off China/EM & CNY."),
    "d212a894-66c2-4c12-85e7-023642eef208": (70.0, 0.60, True, "Cross-asset AI regime catalyst: Huang's return resets risk appetite for AI/semis."),
    "0e48d966-607d-428a-9da5-55cda199b0e1": (38.0, -0.40, True, "Auto-parts supplier weighed down by auto industry weakness -> mild cyclical negative."),
    "4769635c-d73c-4d6d-a339-2c7c372553c6": (90.0, -0.60, True, "Core macro tension: AI boom stoking inflation worries for Fed -> hawkish rates/duration risk."),
    "09a48554-1ccf-4c95-8988-a64213aadf26": (38.0, -0.35, True, "Needham PT cut on Semtech multiples; minor semiconductor valuation note."),
    "801d9b80-1505-427d-b765-87b463489aae": (72.0, -0.60, True, "Flagship AI IPO (Anthropic) breaks below $83 IPO price -> bearish AI equity sentiment."),
    "6a334a04-a6a8-4206-88e2-7a2747db46e3": (64.0, 0.25, True, "Semiconductor sector inflection question around Jensen Huang's return -> constructive watch."),
    "be5cf056-5bb0-4831-9ab0-dc1639767a29": (76.0, 0.55, True, "UK macro demand surprise: strongest retail sales growth in 4 years -> bullish GBP, hawkish BoE watch."),
    "3ad884ce-988d-4feb-a1fe-52beb61440cc": (38.0, 0.05, True, "Restaurant stock (Brinker) upgrade balanced by macro headwinds -> nearly neutral."),
    "a470b0d4-2be7-43e2-b9a2-3e6b95b1413e": (36.0, -0.55, True, "Single-stock biotech trial failure PT cut (Arcus); idiosyncratic negative."),
    "9dd4e628-f664-4dc6-9f51-8b43cb046b6e": (64.0, 0.65, True, "BofA reiterates Buy on Nvidia governance steps -> positive AI bellwether confirmation."),
    "5ea4b6b6-2740-4f2b-8da6-c5950b6ccf7d": (36.0, -0.45, True, "Discretionary apparel PT cut (Canada Goose) on weak demand -> mild negative consumer."),
    "88b43d92-d03d-477e-99a2-3685557e7ddb": (38.0, 0.50, True, "FDA approval PT hike on BridgeBio Pharma; idiosyncratic positive biotech."),
    "9f7b6cca-f733-4815-8073-2f6f4606993a": (34.0, -0.15, True, "BofA cuts Zoom PT on valuation while keeping Buy -> slight negative/mixed."),
    "ae1ab1d5-29e9-440f-b3f6-880ec682870b": (42.0, 0.45, True, "Single-stock health insurer valuation upside conditioned on guidance (OSCR)."),
    "a216d647-f72e-4980-8e1c-73e7d5f67765": (89.0, -0.55, True, "ECB Simkus backs higher bank minimum reserve requirements -> hawkish liquidity tightening."),
    "c5ca7cfc-2b37-4f4d-a52e-d2af2b86a7cd": (82.0, -0.55, True, "Institutional derivatives desk warning (RBC): VIX stays inflated, Nvidia whiplash far from over."),
    "d27e1a3a-02b4-4a41-8afe-ce8e5b7734e7": (74.0, -0.60, True, "Bloomberg: Anthropic falls below $83 IPO price premarket -> AI IPO froth unwinding."),
    "da42c8ec-ed02-4f16-937a-2e5021e7f96d": (56.0, 0.50, True, "Precious metals / Gold miners (GOAU, XAU/USD) constructive accumulation view."),
    "18393151-40bb-486d-814b-3666902aa4d1": (80.0, -0.65, True, "EM FX macro (SocGen): Brazilian fiscal fears push USD/BRL > 6.00 -> bearish BRL/EM risk."),
    "dd421fe0-3ab8-475d-9486-6a4ff48a004e": (5.0, 0.00, False, "Human-interest personal finance story ($500 retirement); pure non-trading noise."),
    "99e2482d-accc-46c9-a56c-f6b6687f322f": (34.0, -0.25, True, "Capcom rating downgrade on limited 2% upside despite record catalog sales -> mild negative."),
    "844feebc-3059-4d5e-ab8d-4566aafa46b7": (38.0, -0.10, True, "Defensive consumer staples valuation caution (PepsiCo) -> neutral/slightly cautious."),
    "4c703cef-8c70-49cc-b04d-871dcd5f98dd": (24.0, 0.00, True, "Raw Q2 earnings transcript for Thai BTS Group Holdings; low global macro signal."),
    "caf03981-fe48-4f7d-b521-134df4b252c8": (18.0, 0.15, False, "Promotional InvestingPro Fair Value marketing headline; low-quality noise."),
    "2a0b9333-ef4a-46f7-9330-32429b7881d2": (68.0, -0.30, True, "Broad US index futures pullback after Nvidia-led rally -> mild risk-off market pulse."),
}


def main() -> None:
    uri = f"file:{quote(DEFAULT_DB)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row

    ids = list(TRADER_GRADES.keys())
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""
        SELECT id, title, source, text_source, coalesce(abstract, '') as abstract,
               substr(coalesce(full_text, ''), 1, 2000) as full_text, published_date,
               source_url, pdf_url
        FROM papers
        WHERE id IN ({placeholders})
        """,
        ids,
    ).fetchall()
    conn.close()

    by_id = {str(r["id"]): dict(r) for r in rows}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"Missing IDs in research.db: {missing}")

    dataset = []
    for doc_id in ids:
        r = by_id[doc_id]
        imp, sent, rel, rationale = TRADER_GRADES[doc_id]
        dataset.append(
            {
                "id": doc_id,
                "title": r["title"],
                "source": r["source"],
                "text_source": r["text_source"] or "snippet",
                "abstract": r["abstract"],
                "full_text": r["full_text"],
                "published_date": str(r["published_date"]) if r["published_date"] else None,
                "url": r["source_url"] or r["pdf_url"],
                "label": {
                    "importance_score": imp,
                    "sentiment_score": sent,
                    "is_relevant": rel,
                    "trader_rationale": rationale,
                },
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(dataset)} trader-annotated articles to {OUT_PATH}")


if __name__ == "__main__":
    main()
