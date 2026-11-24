"""Statistically calibrated, percentile-ranked Market Sentiment Indicator.

Computes a strictly Track-A (market news / desk notes, excluding research papers and
filtered noise) composite score in [-1, 1] using importance-weighted exponential time
decay, then situates that reading inside a 90-day rolling daily historical distribution
(percentile rank, z-score, and regime) globally and per monetary zone.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field

from .config import MONETARY_ZONES

RegimeLabel = Literal["EXTREME_FEAR", "BEARISH", "NEUTRAL", "BULLISH", "EXTREME_GREED"]


@dataclass
class SentimentRecord:
    """Minimal input row required to compute the calibrated sentiment indicator."""

    published_date: datetime
    sentiment_score: float
    impact_score: float | None = None
    sentiment_label: str | None = None
    zones: tuple[str, ...] | list[str] = ("GLB",)
    doc_kind: str = "news"
    analysis_engine: str | None = None
    analysis_tier: str | None = None


class DistributionStats(BaseModel):
    """Empirical summary of trailing daily rolling sentiment windows."""

    history_days: int
    mean: float
    std: float
    min: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    max: float


class ZoneIndicator(BaseModel):
    """Calibrated sentiment indicator for a single monetary zone."""

    zone: str
    doc_count: int
    raw_score: float
    normalized_0_100: float
    historical_percentile: float | None = None
    z_score: float | None = None
    regime: RegimeLabel
    relative_rank: int
    positive_count: int = 0
    negative_count: int = 0
    neutral_count: int = 0


class MarketSentimentIndicator(BaseModel):
    """Complete Market Sentiment Indicator with absolute & relative historical calibration."""

    as_of_utc: str
    window_days: int
    lookback_days: int
    half_life_hours: float
    calibration_status: Literal["calibrated", "warming_up"]
    doc_count: int
    raw_score: float
    normalized_0_100: float
    historical_percentile: float | None = None
    z_score: float | None = None
    regime: RegimeLabel
    distribution: DistributionStats
    engine_coverage: dict[str, int] = Field(default_factory=dict)
    zones: list[ZoneIndicator] = Field(default_factory=list)
    methodology: str


def _naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _regime_from_percentile_or_norm(
    percentile: float | None,
    normalized_0_100: float,
    raw_score: float,
) -> RegimeLabel:
    ref = percentile if percentile is not None else normalized_0_100
    if abs(raw_score) < 0.03 and 25.0 <= normalized_0_100 <= 75.0:
        # Guard against near-zero scores triggering EXTREME_GREED/FEAR on narrow variance windows.
        if ref < 15.0:
            return "BEARISH"
        if ref > 85.0:
            return "BULLISH"
        return "NEUTRAL"
    if ref < 10.0 and raw_score <= -0.04:
        return "EXTREME_FEAR"
    if ref < 30.0:
        return "BEARISH"
    if ref <= 70.0:
        return "NEUTRAL"
    if ref <= 90.0 or raw_score < 0.04:
        return "BULLISH"
    return "EXTREME_GREED"


def _window_weighted_score(
    items: list[tuple[datetime, float, float]],
    ref_time: datetime,
    window_days: int,
    half_life_hours: float,
    min_docs: int,
) -> tuple[float | None, int]:
    """Compute importance-weighted exponential time-decay sentiment over `(ref - window, ref]`."""
    start = ref_time - timedelta(days=window_days)
    w_sum = 0.0
    ws_sum = 0.0
    count = 0

    for pub, score, impact in items:
        if pub <= start or pub > ref_time:
            continue
        age_hours = max(0.0, (ref_time - pub).total_seconds() / 3600.0)
        decay = 2.0 ** (-age_hours / max(1.0, half_life_hours))
        weight = max(float(impact), 10.0) * decay
        w_sum += weight
        ws_sum += weight * float(score)
        count += 1

    if count < min_docs or w_sum <= 0.0:
        return None, count
    return float(np.clip(ws_sum / w_sum, -1.0, 1.0)), count


def _empirical_percentile(history: np.ndarray, current: float) -> float:
    """Mid-rank empirical percentile in [0, 100] with float-tolerance for ties."""
    if history.size == 0:
        return 50.0
    if float(np.std(history)) <= 1e-6 and abs(current - float(np.mean(history))) <= 1e-5:
        return 50.0
    equal_mask = np.isclose(history, current, atol=1e-6)
    less = float(np.sum((history < current) & ~equal_mask))
    equal = float(np.sum(equal_mask))
    return round(100.0 * (less + 0.5 * equal) / history.size, 1)


def _distribution_stats(history: np.ndarray) -> DistributionStats:
    if history.size == 0:
        return DistributionStats(
            history_days=0,
            mean=0.0,
            std=0.0,
            min=0.0,
            p10=0.0,
            p25=0.0,
            p50=0.0,
            p75=0.0,
            p90=0.0,
            max=0.0,
        )
    return DistributionStats(
        history_days=int(history.size),
        mean=round(float(np.mean(history)), 4),
        std=round(float(np.std(history)), 4),
        min=round(float(np.min(history)), 4),
        p10=round(float(np.percentile(history, 10)), 4),
        p25=round(float(np.percentile(history, 25)), 4),
        p50=round(float(np.percentile(history, 50)), 4),
        p75=round(float(np.percentile(history, 75)), 4),
        p90=round(float(np.percentile(history, 90)), 4),
        max=round(float(np.max(history)), 4),
    )


def compute_market_sentiment_indicator(
    records: Iterable[SentimentRecord],
    *,
    now: datetime | None = None,
    window_days: int = 7,
    lookback_days: int = 90,
    half_life_hours: float = 72.0,
    min_window_docs: int = 5,
    min_zone_docs: int = 2,
) -> MarketSentimentIndicator:
    """Compute a normalized, percentile-calibrated market sentiment indicator."""
    ref_now = _naive_utc(now or datetime.now(timezone.utc))

    # Keep strictly market news (exclude research papers & filtered off-topic noise).
    eligible: list[SentimentRecord] = []
    engine_counts: dict[str, int] = {"embedding_prop_v3": 0, "legacy": 0}
    cutoff_all = ref_now - timedelta(days=lookback_days + window_days)
    cutoff_win = ref_now - timedelta(days=window_days)

    for rec in records:
        if rec.doc_kind == "paper" or rec.analysis_tier == "noise_filtered":
            continue
        pub = _naive_utc(rec.published_date)
        if pub <= cutoff_all or pub > ref_now:
            continue
        eligible.append(
            SentimentRecord(
                published_date=pub,
                sentiment_score=float(np.clip(rec.sentiment_score, -1.0, 1.0)),
                impact_score=rec.impact_score if rec.impact_score is not None else 50.0,
                sentiment_label=rec.sentiment_label,
                zones=rec.zones or ("GLB",),
                doc_kind=rec.doc_kind,
                analysis_engine=rec.analysis_engine,
                analysis_tier=rec.analysis_tier,
            )
        )
        if pub > cutoff_win:
            if rec.analysis_engine == "embedding_prop_v3":
                engine_counts["embedding_prop_v3"] += 1
            else:
                engine_counts["legacy"] += 1

    global_items = [
        (r.published_date, r.sentiment_score, float(r.impact_score or 50.0))
        for r in eligible
    ]

    # Current window (require >= min_window_docs, or relax to >= 1 if sparse live feed)
    cur_score, cur_count = _window_weighted_score(
        global_items, ref_now, window_days, half_life_hours, min_window_docs
    )
    if cur_score is None and cur_count == 0:
        cur_score, cur_count = _window_weighted_score(
            global_items, ref_now, window_days, half_life_hours, 1
        )
    if cur_score is None:
        cur_score = 0.0

    # Daily trailing historical series for percentile & z-score calibration
    hist_scores: list[float] = []
    for offset in range(1, lookback_days + 1):
        day_end = ref_now - timedelta(days=offset)
        val, _ = _window_weighted_score(
            global_items, day_end, window_days, half_life_hours, min_window_docs
        )
        if val is not None:
            hist_scores.append(val)

    hist_arr = np.asarray(hist_scores, dtype=np.float64)
    dist = _distribution_stats(hist_arr)
    norm_0_100 = round(50.0 * (cur_score + 1.0), 1)

    if hist_arr.size >= 5:
        pct = _empirical_percentile(hist_arr, cur_score)
        std = float(np.std(hist_arr))
        z_val = round((cur_score - float(np.mean(hist_arr))) / std, 2) if std > 1e-6 else 0.0
    else:
        pct = None
        z_val = None

    cal_status: Literal["calibrated", "warming_up"] = (
        "calibrated" if dist.history_days >= 14 else "warming_up"
    )
    global_regime = _regime_from_percentile_or_norm(pct, norm_0_100, cur_score)

    # Per-zone indicator & relative ranking
    zone_items: dict[str, list[tuple[datetime, float, float]]] = {z: [] for z in MONETARY_ZONES}
    zone_counts_lbl: dict[str, list[str]] = {z: [] for z in MONETARY_ZONES}
    for r in eligible:
        r_zones = {z.upper() for z in r.zones if z and z.upper() in zone_items} or {"GLB"}
        for z in r_zones:
            zone_items[z].append((r.published_date, r.sentiment_score, float(r.impact_score or 50.0)))
            if r.published_date > cutoff_win:
                lbl = (r.sentiment_label or "").lower()
                if lbl in ("positive", "bullish") or (not lbl and r.sentiment_score > 0.05):
                    zone_counts_lbl[z].append("pos")
                elif lbl in ("negative", "bearish") or (not lbl and r.sentiment_score < -0.05):
                    zone_counts_lbl[z].append("neg")
                else:
                    zone_counts_lbl[z].append("neu")

    raw_zones: list[ZoneIndicator] = []
    for z in MONETARY_ZONES:
        items = zone_items[z]
        z_score_cur, z_cnt = _window_weighted_score(
            items, ref_now, window_days, half_life_hours, 1
        )
        if z_score_cur is None:
            z_score_cur = 0.0
        z_norm = round(50.0 * (z_score_cur + 1.0), 1)

        z_hist: list[float] = []
        for offset in range(1, lookback_days + 1):
            day_end = ref_now - timedelta(days=offset)
            zv, _ = _window_weighted_score(
                items, day_end, window_days, half_life_hours, min_zone_docs
            )
            if zv is not None:
                z_hist.append(zv)
        zh_arr = np.asarray(z_hist, dtype=np.float64)
        if zh_arr.size >= 5:
            z_pct = _empirical_percentile(zh_arr, z_score_cur)
            z_std = float(np.std(zh_arr))
            z_z = round((z_score_cur - float(np.mean(zh_arr))) / z_std, 2) if z_std > 1e-6 else 0.0
        else:
            z_pct = None
            z_z = None

        lbls = zone_counts_lbl[z]
        raw_zones.append(
            ZoneIndicator(
                zone=z,
                doc_count=z_cnt,
                raw_score=round(z_score_cur, 4),
                normalized_0_100=z_norm,
                historical_percentile=z_pct,
                z_score=z_z,
                regime=_regime_from_percentile_or_norm(z_pct, z_norm, z_score_cur),
                relative_rank=0,
                positive_count=sum(1 for x in lbls if x == "pos"),
                negative_count=sum(1 for x in lbls if x == "neg"),
                neutral_count=sum(1 for x in lbls if x == "neu"),
            )
        )

    # Rank zones from highest raw_score (rank 1 = most bullish bloc) to lowest.
    ranked_order = sorted(
        range(len(raw_zones)),
        key=lambda i: (raw_zones[i].doc_count > 0, raw_zones[i].raw_score),
        reverse=True,
    )
    for rank_pos, idx in enumerate(ranked_order, start=1):
        raw_zones[idx].relative_rank = rank_pos

    return MarketSentimentIndicator(
        as_of_utc=ref_now.isoformat() + "Z",
        window_days=window_days,
        lookback_days=lookback_days,
        half_life_hours=half_life_hours,
        calibration_status=cal_status,
        doc_count=cur_count,
        raw_score=round(cur_score, 4),
        normalized_0_100=norm_0_100,
        historical_percentile=pct,
        z_score=z_val,
        regime=global_regime,
        distribution=dist,
        engine_coverage=engine_counts,
        zones=raw_zones,
        methodology=(
            f"Track-A news only (excluding research papers & filtered noise), weighted by "
            f"max(importance, 10) * 2^(-age_hours/{half_life_hours:.0f}h) over a {window_days}d window, "
            f"calibrated against {dist.history_days} trailing daily windows over {lookback_days}d."
        ),
    )
