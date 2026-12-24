"""Lightweight Ollama embedding client, Matryoshka truncation, int8 compression,
vector-first trader scoring, and Ridge linear calibration head."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import httpx
import numpy as np

from .config import DEFAULT_SUPERVISED_HEAD_PATH, MONETARY_ZONES, SOURCE_TIERS, Settings
from .schemas import ContentDepth, Direction


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-norm protection."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def quantize_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 scalar quantization (4x smaller than float32)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-12).astype(np.float16)
    q = np.clip(np.round(arr / scales.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scales.squeeze(1)


def dequantize_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reconstruct normalized float32 vectors from int8 quantized embeddings."""
    vecs = q.astype(np.float32) * scales.astype(np.float32)[:, None]
    return l2_normalize(vecs)


class OllamaEmbedder:
    """Client over Ollama's local `/api/embed` endpoint with Matryoshka truncation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._client = httpx.Client(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.http_timeout_seconds,
        )

    def embed(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed a list of texts into L2-normalized float32 vectors of shape (N, embed_dim)."""
        if not texts:
            return np.zeros((0, self.settings.embed_dim), dtype=np.float32)

        all_vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else "empty" for t in texts[i : i + batch_size]]
            resp = self._client.post(
                "/api/embed",
                json={
                    "model": self.settings.embed_model,
                    "input": batch,
                    "keep_alive": self.settings.embed_keep_alive,
                    "options": {"num_ctx": self.settings.embed_num_ctx},
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            raw = np.asarray(payload["embeddings"], dtype=np.float32)
            if raw.shape[1] > self.settings.embed_dim:
                raw = raw[:, : self.settings.embed_dim]
            all_vecs.append(l2_normalize(raw))

        return np.vstack(all_vecs)

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text into a 1D normalized vector."""
        return self.embed([text])[0]

    def close(self) -> None:
        self._client.close()


# Bilingual FR/EN anchors for fast zero-LLM theme classification and noise gating.
POSITIVE_ANCHORS: dict[str, str] = {
    "Central Banks & Rates": (
        "Federal Reserve FOMC ECB BCE Bank of England Bank of Japan interest rates "
        "monetary policy rate hike rate cut bond yields inflation CPI PCE sovereign debt "
        "taux directeurs politique monétaire banque centrale obligations rendement inflation"
    ),
    "FX & Currencies": (
        "Forex foreign exchange currency pairs EURUSD USDJPY GBPUSD DXY dollar euro yen "
        "sterling carry trade capital flows exchange rate intervention "
        "devises taux de change parité monétaire dollar euro yen"
    ),
    "Equities & Earnings": (
        "Stock market equities S&P 500 Nasdaq earnings report revenue guidance valuation "
        "corporate profit margins IPO dividends sector rotation "
        "actions bourse résultats trimestriels valorisation bénéfices dividendes"
    ),
    "Commodities & Energy": (
        "Crude oil Brent WTI OPEC natural gas gold silver copper metals agriculture "
        "supply shock commodity futures inventory "
        "pétrole gaz naturel or matières premières énergie métaux"
    ),
    "Crypto & DeFi": (
        "Bitcoin Ethereum cryptocurrency digital assets DeFi stablecoins blockchain "
        "liquidity pools on-chain ETF flows tokenization "
        "cryptomonnaies actifs numériques finance décentralisée"
    ),
    "Volatility & Derivatives": (
        "Implied volatility VIX options skew gamma delta hedging futures term structure "
        "tail risk credit spreads swaps derivatives pricing "
        "volatilité implicite options produits dérivés couverture risque extrême"
    ),
    "Quant & Portfolio Theory": (
        "Quantitative finance alpha factor investing statistical arbitrage portfolio optimization "
        "Sharpe ratio VaR CVaR backtest predictive density stochastic calculus machine learning finance "
        "finance quantitative optimisation portefeuille arbitrage statistique gestion du risque"
    ),
    "Macro & Geopolitics": (
        "GDP growth recession unemployment labor market NFP PMI trade tariffs fiscal deficit "
        "sanctions geopolitical shock global macro outlook "
        "croissance PIB récession chômage balance commerciale déficit budgétaire macroéconomie"
    ),
}

NEGATIVE_ANCHORS: dict[str, str] = {
    "Medicine & Healthcare": (
        "Clinical trial oncology cancer biopsy surgery hospital patient medical diagnosis "
        "sentinel node dissection therapeutic healthcare "
        "médecine chirurgie clinique cancer biopsie patient hôpital"
    ),
    "Biology & Ecology": (
        "Wildlife conservation biodiversity ecosystem forest species habitat zoology "
        "human-wildlife conflict animal population renewable residential penetration "
        "biologie écologie faune sauvage conservation biodiversité espèce animale"
    ),
    "Non-Financial Politics & Culture": (
        "Parliamentary procedure legislative history sociology literature art museum sports "
        "educational curriculum urban architecture real estate conference "
        "politique parlementaire sociologie littérature art sport enseignement"
    ),
}

HIGH_IMPACT_ANCHOR: str = (
    "Central bank rate decision FOMC ECB surprise CPI PCE inflation shock NFP payrolls "
    "FX intervention sovereign yield spread crisis quantitative tail risk alpha model "
    "major market selloff or rally breaking macro catalyst "
    "décision banque centrale choc inflation taux directeurs crise obligataire modèle quantitatif"
)

ROUTINE_ANCHOR: str = (
    "Routine daily closing summary small cap stock moves regular commentary informal survey "
    "minor regional conference administrative report incremental update "
    "résumé quotidien clôture commentaire de routine rapport administratif"
)

BULLISH_ANCHOR: str = (
    "Market rally gains surge breakout rebound strong earnings beat upside momentum "
    "risk-on inflows rate cut support recovery expansion bullish outlook "
    "hausse rebond progression solide flux acheteurs reprise optimisme haussier"
)

BEARISH_ANCHOR: str = (
    "Market selloff slump crash recession risk inflation threat hawkish tightening "
    "losses decline downgrade geopolitical crisis fear risk-off pressure bearish "
    "baisse chute repli risque récession pression baissière crainte dégradation"
)

_ZONE_PATTERNS: dict[str, re.Pattern[str]] = {
    "USD": re.compile(r"\b(?:usd|dollar|fed|fomc|u\.s\.|us\b|treasury|pce|nasdaq|s&p|nvda|wall street)\b", re.I),
    "EUR": re.compile(r"\b(?:eur|euro|ecb|bce|eurozone|bund|oat|france|germany|flatexdegiro)\b", re.I),
    "GBP": re.compile(r"\b(?:gbp|sterling|pound|boe|bank of england|gilt|uk\b|britain)\b", re.I),
    "JPY": re.compile(r"\b(?:jpy|yen|boj|bank of japan|japan|tokyo|nikkei)\b", re.I),
    "CHF": re.compile(r"\b(?:chf|swiss|snb|switzerland|franc)\b", re.I),
    "CAD": re.compile(r"\b(?:cad|loonie|bank of canada|canada|canadian)\b", re.I),
    "AUD": re.compile(r"\b(?:aud|rba|australia|australian)\b", re.I),
    "NZD": re.compile(r"\b(?:nzd|rbnz|new zealand|kiwi)\b", re.I),
    "CNY": re.compile(r"\b(?:cny|rmb|yuan|renminbi|pboc|china|chinese|beijing)\b", re.I),
}


def detect_monetary_zones(text: str) -> list[str]:
    """Fast deterministic detection of monetary zones from text."""
    found = [z for z in MONETARY_ZONES if z in _ZONE_PATTERNS and _ZONE_PATTERNS[z].search(text)]
    return found[:3] if found else ["GLB"]


def _source_tier_bonus(source: str) -> float:
    low = (source or "").lower()
    for key, bonus in SOURCE_TIERS.items():
        if key in low:
            return bonus
    return 0.0


@dataclass
class RoutingResult:
    """Output from the fast embedding-based semantic router."""

    semantic_relevance_score: float
    is_financial_relevant: bool
    themes: list[str]
    max_pos_sim: float
    max_neg_sim: float


@dataclass
class VectorScoreResult:
    """Zero-LLM vector-first scoring output (< 0.2 ms/doc)."""

    semantic_relevance_score: float
    is_financial_relevant: bool
    vector_importance_score: float
    vector_sentiment_score: float
    vector_sentiment_label: Direction
    themes: list[str]
    monetary_zones: list[str]


class SemanticRouter:
    """Zero-LLM bilingual router using pre-embedded financial & off-topic anchors."""

    def __init__(
        self,
        embedder: OllamaEmbedder,
        threshold: float = 38.0,
    ) -> None:
        self.threshold = threshold
        self.pos_labels = list(POSITIVE_ANCHORS.keys())
        self.neg_labels = list(NEGATIVE_ANCHORS.keys())

        all_texts = (
            list(POSITIVE_ANCHORS.values())
            + list(NEGATIVE_ANCHORS.values())
            + [HIGH_IMPACT_ANCHOR, ROUTINE_ANCHOR, BULLISH_ANCHOR, BEARISH_ANCHOR]
        )
        all_vecs = embedder.embed(all_texts)
        n_pos = len(self.pos_labels)
        n_neg = len(self.neg_labels)
        self.pos_vecs = all_vecs[:n_pos]
        self.neg_vecs = all_vecs[n_pos : n_pos + n_neg]
        self.high_impact_vec = all_vecs[-4]
        self.routine_vec = all_vecs[-3]
        self.bullish_vec = all_vecs[-2]
        self.bearish_vec = all_vecs[-1]

    def route(self, doc_vec: np.ndarray, top_themes: int = 3) -> RoutingResult:
        """Score financial relevance (0-100) and pick top themes for a document vector."""
        vec = l2_normalize(doc_vec)[0]
        pos_sims = self.pos_vecs @ vec
        neg_sims = self.neg_vecs @ vec

        max_pos = float(np.max(pos_sims))
        max_neg = float(np.max(neg_sims))
        margin = max_pos - max_neg

        raw_score = 50.0 + (margin * 220.0) + ((max_pos - 0.35) * 60.0)
        score = float(np.clip(round(raw_score, 1), 0.0, 100.0))

        ranked_idx = np.argsort(pos_sims)[::-1]
        themes: list[str] = []
        for idx in ranked_idx[:top_themes]:
            if float(pos_sims[idx]) >= 0.25 or not themes:
                themes.append(self.pos_labels[int(idx)])

        return RoutingResult(
            semantic_relevance_score=score,
            is_financial_relevant=score >= self.threshold,
            themes=themes,
            max_pos_sim=round(max_pos, 4),
            max_neg_sim=round(max_neg, 4),
        )


class VectorScorer:
    """Fast 100% vector-space scoring (supervised dual-projection Ridge when available)."""

    def __init__(
        self,
        router: SemanticRouter,
        supervised_head_path: str | Path | None = DEFAULT_SUPERVISED_HEAD_PATH,
    ) -> None:
        self.router = router
        self.supervised_head = None
        if supervised_head_path and Path(supervised_head_path).exists():
            try:
                from .supervised import SupervisedTraderHead

                self.supervised_head = SupervisedTraderHead.load(supervised_head_path)
            except Exception:
                self.supervised_head = None

    def score(
        self,
        doc_vec: np.ndarray,
        text: str,
        source: str,
        content_depth: ContentDepth,
    ) -> VectorScoreResult:
        """Score a document purely from its embedding vector and lightweight cues."""
        vec = l2_normalize(doc_vec)[0]
        route = self.router.route(vec)

        if self.supervised_head is not None:
            from .supervised import build_semantic_features

            f_imp, f_sent = build_semantic_features(
                self.router, vec.reshape(1, -1), [source], [content_depth]
            )
            if f_imp.shape[1] == self.supervised_head.importance_head.weights.shape[0]:
                pred = self.supervised_head.predict_one(f_imp[0], f_sent[0])
                is_rel = route.is_financial_relevant and pred.is_relevant
                return VectorScoreResult(
                    semantic_relevance_score=route.semantic_relevance_score,
                    is_financial_relevant=is_rel,
                    vector_importance_score=pred.importance_score if is_rel else round(route.semantic_relevance_score * 0.35, 1),
                    vector_sentiment_score=pred.sentiment_score if is_rel else 0.0,
                    vector_sentiment_label=pred.sentiment_label if is_rel else "neutral",
                    themes=route.themes,
                    monetary_zones=detect_monetary_zones(text),
                )

        impact_margin = float((self.router.high_impact_vec @ vec) - (self.router.routine_vec @ vec))
        sent_margin = float((self.router.bullish_vec @ vec) - (self.router.bearish_vec @ vec))

        # Smooth tanh calibration with +0.055 empirical baseline centering on financial news
        sent_score = float(np.clip(round(math.tanh((sent_margin + 0.055) * 3.5), 3), -1.0, 1.0))
        if sent_score >= 0.12:
            sent_label: Direction = "bullish"
        elif sent_score <= -0.12:
            sent_label = "bearish"
        else:
            sent_label = "neutral"

        if not route.is_financial_relevant:
            imp = round(route.semantic_relevance_score * 0.35, 1)
        else:
            depth_bonus = 4.0 if content_depth == "full_text" else 0.0
            base_imp = (
                0.45 * route.semantic_relevance_score
                + 18.0
                + impact_margin * 140.0
                + _source_tier_bonus(source)
                + depth_bonus
            )
            imp = float(np.clip(round(base_imp, 1), 10.0, 96.0))

        return VectorScoreResult(
            semantic_relevance_score=route.semantic_relevance_score,
            is_financial_relevant=route.is_financial_relevant,
            vector_importance_score=imp,
            vector_sentiment_score=sent_score,
            vector_sentiment_label=sent_label,
            themes=route.themes,
            monetary_zones=detect_monetary_zones(text),
        )


class RidgeCalibrationHead:
    """Closed-form L2-regularized linear head trained on embeddings in < 5 ms."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = l2_reg
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeCalibrationHead":
        """Fit ridge regression `(X^T X + lam I)^-1 X^T y` with centered target."""
        arr = np.asarray(X, dtype=np.float32)
        target = np.asarray(y, dtype=np.float32)
        self.bias = float(np.mean(target))
        y_centered = target - self.bias
        dim = arr.shape[1]
        gram = arr.T @ arr + self.l2_reg * np.eye(dim, dtype=np.float32)
        self.weights = np.linalg.solve(gram, arr.T @ y_centered)
        return self

    def predict(self, X: np.ndarray, clip_range: tuple[float, float] | None = None) -> np.ndarray:
        """Predict calibrated scores from embedding matrix."""
        if self.weights is None:
            raise RuntimeError("RidgeCalibrationHead must be fit before calling predict")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        preds = arr @ self.weights + self.bias
        if clip_range is not None:
            preds = np.clip(preds, clip_range[0], clip_range[1])
        return preds.astype(np.float32)
