"""Track B: Quantitative & Financial Research Paper Classifier (`QuantPaperEngine`).

Shares the single `OllamaEmbedder` backbone with `MarketNewsEngine` (zero extra VRAM),
classifying research papers into strategy families, quantitative concepts, methodology types,
and trading applicability without forcing directional bullish/bearish market sentiment.
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict

import httpx
import numpy as np
from pydantic import BaseModel, Field

from .analyzer import _extract_json_payload, _prepare_llm_excerpt
from .config import Settings
from .embedder import NEGATIVE_ANCHORS, OllamaEmbedder, l2_normalize
from .ingest import build_identity_text
from .schemas import (
    DocumentInput,
    FamilyRollup,
    PaperClassification,
    PaperCorpusSummary,
    StrategyMatch,
)

STRATEGY_FAMILY_ANCHORS: dict[str, str] = {
    "Momentum & Trend Following": (
        "Time-series momentum trend following CTA managed futures breakout persistence "
        "moving average crossover autocorrelation price trend "
        "suivi de tendance momentum séries temporelles persistance des rendements"
    ),
    "Mean Reversion & Stat-Arb": (
        "Pairs trading statistical arbitrage cointegration Ornstein-Uhlenbeck mean reversion "
        "spread convergence relative value contrarian reversal "
        "retour à la moyenne arbitrage statistique cointégration pairs trading"
    ),
    "Factor Investing & Cross-Sectional Alpha": (
        "Cross-sectional asset pricing Fama-French value quality carry low volatility momentum "
        "risk premia anomaly factor model alpha cross-section "
        "investissement factoriel prime de risque anomalie valorisation actions"
    ),
    "Volatility, Options & Derivatives": (
        "Implied volatility surface stochastic volatility rough volatility Heston SABR "
        "options pricing delta gamma hedging variance risk premium skew VIX "
        "volatilité stochastique options produits dérivés couverture surface de volatilité"
    ),
    "Portfolio Optimization & Tail Risk": (
        "Portfolio optimization Markowitz Black-Litterman risk parity CVaR Expected Shortfall "
        "Value at Risk tail risk drawdown covariance shrinkage Kelly criterion "
        "optimisation de portefeuille risque extrême allocation d'actifs gestion des risques"
    ),
    "Market Microstructure & Execution": (
        "Limit order book market making bid-ask spread price impact optimal execution Almgren-Chriss "
        "high frequency trading order flow toxicity adverse selection "
        "microstructure de marché carnet d'ordres exécution optimale liquidité haute fréquence"
    ),
    "Macro, Rates & FX Policy": (
        "Central bank monetary policy transmission Taylor rule yield curve term structure "
        "exchange rate determination sovereign spreads inflation expectations DSGE macroeconomics "
        "politique monétaire courbe des taux macroéconomie change inflation banque centrale"
    ),
    "Machine Learning, NLP & Alt-Data": (
        "Machine learning deep learning transformers reinforcement learning neural network "
        "natural language processing sentiment extraction alternative data satellite "
        "apprentissage automatique réseaux de neurones traitement du langage données alternatives"
    ),
    "Crypto, DeFi & Market Design": (
        "Decentralized finance automated market maker AMM Uniswap blockchain stablecoin "
        "Bitcoin microstructure MEV tokenization digital currency CBDC "
        "finance décentralisée cryptomonnaies blockchain teneur de marché automatisé"
    ),
}

QUANT_CONCEPT_SPECS: dict[str, tuple[re.Pattern[str], str]] = {
    "CVaR / Expected Shortfall": (
        re.compile(r"\b(?:cvar|expected shortfall|conditional value[- ]at[- ]risk|tail risk)\b", re.I),
        "Conditional Value-at-Risk CVaR Expected Shortfall tail risk optimization",
    ),
    "Rough / Stochastic Volatility": (
        re.compile(r"\b(?:rough|fractional|stochastic volatility|heston|sabr|range volatility)\b", re.I),
        "Stochastic volatility rough fractional volatility estimator Heston model",
    ),
    "Predictive Density & Forecasting": (
        re.compile(r"\b(?:predictive densit|forecast|nowcast|conditional distribution|quantile)\b", re.I),
        "Conditional predictive density forecasting distributional evaluation",
    ),
    "Regime Switching": (
        re.compile(r"\b(?:regime[- ]switching|markov[- ]switching|structural break|hidden markov)\b", re.I),
        "Markov regime switching structural break state-dependent volatility",
    ),
    "Cointegration & Stat-Arb": (
        re.compile(r"\b(?:cointegrat|ornstein[- ]uhlenbeck|pairs trading|mean[- ]revert)\b", re.I),
        "Cointegration pairs trading Ornstein-Uhlenbeck mean reversion spread",
    ),
    "Portfolio Optimization": (
        re.compile(r"\b(?:portfolio optim|mean[- ]variance|markowitz|risk parity|discrete portfolio)\b", re.I),
        "Portfolio allocation discrete optimization risk parity covariance matrix",
    ),
    "Bayesian Inference": (
        re.compile(r"\b(?:bayesian|posterior|mcmc|prior|variational inference)\b", re.I),
        "Bayesian estimation posterior distribution MCMC shrinkage prior",
    ),
    "Order Book & Execution": (
        re.compile(r"\b(?:order book|bid[- ]ask|market making|price impact|execution|microstructure)\b", re.I),
        "Limit order book market making liquidity execution cost",
    ),
    "Machine Learning & NLP": (
        re.compile(r"\b(?:machine learning|deep learning|neural|transformer|llm|reinforcement learning|nlp)\b", re.I),
        "Neural networks machine learning NLP reinforcement learning finance",
    ),
    "Yield Curve & Term Structure": (
        re.compile(r"\b(?:yield curve|term structure|sovereign spread|bond yield|duration)\b", re.I),
        "Interest rate term structure sovereign yield curve bond pricing",
    ),
    "Liquidity & Funding Risk": (
        re.compile(r"\b(?:liquidity shock|funding liquidity|repo|collateral|credit spread|systemic risk)\b", re.I),
        "Funding liquidity shock systemic risk interbank collateral stress",
    ),
    "Monetary Transmission": (
        re.compile(r"\b(?:monetary policy|central bank|taylor rule|inflation expectation|qe|rate pass-through)\b", re.I),
        "Monetary policy transmission central bank interest rate expectations",
    ),
    "Factor Pricing & Alpha": (
        re.compile(r"\b(?:factor|fama[- ]french|cross[- ]sectional|risk premia|alpha|anomal)\b", re.I),
        "Cross-sectional return predictability factor risk premia asset pricing",
    ),
    "DeFi & Crypto Market Design": (
        re.compile(r"\b(?:defi|automated market maker|amm|stablecoin|blockchain|crypto|cbdc)\b", re.I),
        "Decentralized finance DeFi AMM liquidity pool stablecoin CBDC",
    ),
}

APPLICABLE_QUANT_ANCHOR: str = (
    "Systematic trading strategy portfolio construction volatility estimator alpha signal "
    "risk management backtest empirical return predictability execution hedging "
    "stratégie systématique gestion du risque signal alpha construction de portefeuille"
)

PURE_THEORY_ANCHOR: str = (
    "Abstract legislative history sociological survey institutional governance descriptive policy "
    "qualitative commentary historical narrative non-tradable theory "
    "histoire institutionnelle analyse qualitative sociologie théorie descriptive"
)

METHODOLOGY_ANCHORS: dict[str, str] = {
    "empirical": "Empirical backtest historical panel dataset regression cross-sectional market data",
    "econometric": "Econometric estimator hypothesis test predictive density asymptotic distribution",
    "ml_ai": "Machine learning neural network reinforcement learning NLP LLM algorithm",
    "theoretical": "Stochastic calculus closed-form equilibrium theorem mathematical derivation proof",
    "survey": "Literature review taxonomy conceptual framework qualitative policy survey",
}


class _LLMPaperExtraction(BaseModel):
    trading_applicability_score: float = Field(ge=0.0, le=100.0)
    research_question: str
    methodology_summary: str
    trading_takeaway: str


class PaperVectorClassifier:
    """Zero-LLM vector classifier for quantitative research papers."""

    def __init__(self, embedder: OllamaEmbedder, relevance_threshold: float = 38.0) -> None:
        self.relevance_threshold = relevance_threshold
        self.family_names = list(STRATEGY_FAMILY_ANCHORS.keys())
        self.concept_names = list(QUANT_CONCEPT_SPECS.keys())
        self.method_names = list(METHODOLOGY_ANCHORS.keys())
        self.neg_names = list(NEGATIVE_ANCHORS.keys())

        texts = (
            list(STRATEGY_FAMILY_ANCHORS.values())
            + [spec[1] for spec in QUANT_CONCEPT_SPECS.values()]
            + list(METHODOLOGY_ANCHORS.values())
            + list(NEGATIVE_ANCHORS.values())
            + [APPLICABLE_QUANT_ANCHOR, PURE_THEORY_ANCHOR]
        )
        vecs = embedder.embed(texts)

        p = 0
        self.family_vecs = vecs[p : p + len(self.family_names)]
        p += len(self.family_names)
        self.concept_vecs = vecs[p : p + len(self.concept_names)]
        p += len(self.concept_names)
        self.method_vecs = vecs[p : p + len(self.method_names)]
        p += len(self.method_names)
        self.neg_vecs = vecs[p : p + len(self.neg_names)]
        self.applicable_vec = vecs[-2]
        self.theory_vec = vecs[-1]

    def classify(
        self,
        doc_vec: np.ndarray,
        text: str,
        content_depth: str,
    ) -> dict:
        """Classify a single paper vector into families, concepts, methodology, and applicability."""
        vec = l2_normalize(doc_vec)[0]
        fam_sims = self.family_vecs @ vec
        neg_sims = self.neg_vecs @ vec

        max_pos = float(np.max(fam_sims))
        max_neg = float(np.max(neg_sims))
        margin = max_pos - max_neg
        rel_score = float(np.clip(round(50.0 + margin * 220.0 + (max_pos - 0.34) * 60.0, 1), 0.0, 100.0))
        is_rel = rel_score >= self.relevance_threshold

        # Methodology type
        m_sims = self.method_vecs @ vec
        method_type = self.method_names[int(np.argmax(m_sims))]

        if not is_rel:
            return {
                "relevance_score": rel_score,
                "is_quant_relevant": False,
                "strategy_families": [],
                "quant_concepts": [],
                "methodology_type": method_type,
                "trading_applicability_score": round(rel_score * 0.3, 1),
            }

        # Top-3 strategy families
        fam_order = np.argsort(fam_sims)[::-1]
        families: list[StrategyMatch] = []
        for idx in fam_order[:3]:
            sim = float(fam_sims[int(idx)])
            if sim >= 0.24 or not families:
                families.append(
                    StrategyMatch(
                        family=self.family_names[int(idx)],
                        score=round(float(np.clip(sim, 0.0, 1.0)), 3),
                    )
                )

        # Hybrid lexical + semantic quant concepts
        concepts: list[str] = []
        for cname, (pattern, _) in QUANT_CONCEPT_SPECS.items():
            if pattern.search(text):
                concepts.append(cname)
        if len(concepts) < 2:
            c_sims = self.concept_vecs @ vec
            for idx in np.argsort(c_sims)[::-1]:
                cname = self.concept_names[int(idx)]
                if cname not in concepts and float(c_sims[int(idx)]) >= 0.34:
                    concepts.append(cname)
                if len(concepts) >= 3:
                    break

        # Trading applicability (0-100)
        app_margin = float((self.applicable_vec @ vec) - (self.theory_vec @ vec))
        depth_bonus = 4.0 if content_depth == "full_text" else 0.0
        raw_app = 0.45 * rel_score + 16.0 + app_margin * 150.0 + depth_bonus
        applicability = float(np.clip(round(raw_app, 1), 15.0, 95.0))

        return {
            "relevance_score": rel_score,
            "is_quant_relevant": True,
            "strategy_families": families,
            "quant_concepts": concepts[:5],
            "methodology_type": method_type,
            "trading_applicability_score": applicability,
        }


class QuantPaperEngine:
    """Dual-track paper classifier sharing one OllamaEmbedder with optional Top-K LFM3."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: OllamaEmbedder | None = None,
        classifier: PaperVectorClassifier | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or OllamaEmbedder(self.settings)
        self.classifier = classifier or PaperVectorClassifier(
            self.embedder, relevance_threshold=self.settings.noise_gate_threshold
        )
        self._client = httpx.Client(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.http_timeout_seconds,
        )

    def _call_lfm3_paper(
        self,
        doc: DocumentInput,
        families: list[str],
        concepts: list[str],
    ) -> _LLMPaperExtraction:
        system_prompt = (
            "You are a senior quantitative researcher summarizing a financial/economic research paper. "
            "Reply ONLY with a single valid JSON object (no markdown, no prose):\n"
            "{\n"
            '  "trading_applicability_score": <float 0-100>,\n'
            '  "research_question": "<1 concise sentence>",\n'
            '  "methodology_summary": "<1-2 concise sentences on model/estimator/data>",\n'
            '  "trading_takeaway": "<1-2 concise sentences on practical quant/trading usage>"\n'
            "}\n"
            "Rules:\n"
            "- If CONTENT_DEPTH is snippet_only, do NOT invent dataset sizes or backtest numbers.\n"
            "- trading_applicability_score: 80-100 = direct alpha, hedging, volatility, or portfolio construction tool; "
            "50-79 = useful macro/econometric insight; 0-49 = mostly descriptive/policy."
        )
        user_prompt = (
            f"STRATEGY_FAMILIES: {', '.join(families)}\n"
            f"CONCEPTS: {', '.join(concepts)}\n\n"
            f"{_prepare_llm_excerpt(doc)}"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_exc: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            if attempt > 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Return ONLY valid minified JSON with keys: "
                            "trading_applicability_score, research_question, methodology_summary, trading_takeaway."
                        ),
                    }
                )
            resp = self._client.post(
                "/api/chat",
                json={
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "options": {
                        "temperature": 0.1,
                        "num_ctx": 4096,
                        "num_predict": 350,
                        "repeat_penalty": 1.15,
                    },
                },
                timeout=45.0,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            try:
                return _LLMPaperExtraction.model_validate(_extract_json_payload(content))
            except Exception as exc:
                last_exc = exc
                messages.append({"role": "assistant", "content": content})

        assert last_exc is not None
        raise last_exc

    def analyze_batch(
        self,
        papers: list[DocumentInput],
        selective_llm: bool = True,
        max_llm_calls: int | None = None,
        use_llm: bool | None = None,
    ) -> list[PaperClassification]:
        """Classify 100% of papers via vectors, optionally enriching with LFM3 when `use_llm` is enabled."""
        if not papers:
            return []

        texts = [build_identity_text(p) for p in papers]
        t0 = time.perf_counter()
        vecs = self.embedder.embed(texts)
        per_doc_ms = ((time.perf_counter() - t0) * 1000.0) / len(papers)

        classified = [
            (idx, doc, self.classifier.classify(vec, txt, doc.content_depth))
            for idx, (doc, txt, vec) in enumerate(zip(papers, texts, vecs))
        ]

        effective_use_llm = (
            self.settings.use_llm_by_default if use_llm is None else use_llm
        )
        if not effective_use_llm or max_llm_calls == 0:
            llm_indices: set[int] = set()
        elif selective_llm:
            candidates = [
                (idx, info["trading_applicability_score"])
                for idx, _, info in classified
                if info["is_quant_relevant"]
                and info["trading_applicability_score"] >= self.settings.paper_applicability_threshold
            ]
            candidates.sort(key=lambda x: x[1], reverse=True)
            cap = max_llm_calls if max_llm_calls is not None else self.settings.top_k_papers_llm
            chosen = candidates[:cap] if cap is not None else candidates
            llm_indices = {idx for idx, _ in chosen}
        else:
            llm_indices = {idx for idx, _, info in classified if info["is_quant_relevant"]}

        results: list[PaperClassification] = []
        for idx, doc, info in classified:
            if not info["is_quant_relevant"]:
                results.append(
                    PaperClassification(
                        doc_id=doc.id,
                        title=doc.title,
                        source=doc.source,
                        published_date=doc.published_date,
                        content_depth=doc.content_depth,
                        is_quant_relevant=False,
                        relevance_score=info["relevance_score"],
                        trading_applicability_score=info["trading_applicability_score"],
                        strategy_families=info["strategy_families"],
                        quant_concepts=info["quant_concepts"],
                        methodology_type=info["methodology_type"],
                        research_question="Filtered out as non-financial / off-topic academic noise.",
                        embed_ms=round(per_doc_ms, 2),
                        llm_ms=0.0,
                        skipped_llm=True,
                        analysis_tier="noise_filtered",
                    )
                )
                continue

            if idx in llm_indices:
                t1 = time.perf_counter()
                try:
                    ext = self._call_lfm3_paper(
                        doc,
                        [f.family for f in info["strategy_families"]],
                        info["quant_concepts"],
                    )
                    llm_ms = (time.perf_counter() - t1) * 1000.0
                    results.append(
                        PaperClassification(
                            doc_id=doc.id,
                            title=doc.title,
                            source=doc.source,
                            published_date=doc.published_date,
                            content_depth=doc.content_depth,
                            is_quant_relevant=True,
                            relevance_score=info["relevance_score"],
                            trading_applicability_score=round(float(ext.trading_applicability_score), 1),
                            strategy_families=info["strategy_families"],
                            quant_concepts=info["quant_concepts"],
                            methodology_type=info["methodology_type"],
                            research_question=ext.research_question.strip(),
                            methodology_summary=ext.methodology_summary.strip(),
                            trading_takeaway=ext.trading_takeaway.strip(),
                            embed_ms=round(per_doc_ms, 2),
                            llm_ms=round(llm_ms, 2),
                            skipped_llm=False,
                            analysis_tier="lfm3_enriched",
                        )
                    )
                    continue
                except Exception as exc:
                    llm_ms = (time.perf_counter() - t1) * 1000.0
                    results.append(
                        PaperClassification(
                            doc_id=doc.id,
                            title=doc.title,
                            source=doc.source,
                            published_date=doc.published_date,
                            content_depth=doc.content_depth,
                            is_quant_relevant=True,
                            relevance_score=info["relevance_score"],
                            trading_applicability_score=info["trading_applicability_score"],
                            strategy_families=info["strategy_families"],
                            quant_concepts=info["quant_concepts"],
                            methodology_type=info["methodology_type"],
                            research_question=f"LFM3 fallback ({type(exc).__name__}): {doc.title}",
                            embed_ms=round(per_doc_ms, 2),
                            llm_ms=round(llm_ms, 2),
                            skipped_llm=False,
                            analysis_tier="vector_only",
                        )
                    )
                    continue

            results.append(
                PaperClassification(
                    doc_id=doc.id,
                    title=doc.title,
                    source=doc.source,
                    published_date=doc.published_date,
                    content_depth=doc.content_depth,
                    is_quant_relevant=True,
                    relevance_score=info["relevance_score"],
                    trading_applicability_score=info["trading_applicability_score"],
                    strategy_families=info["strategy_families"],
                    quant_concepts=info["quant_concepts"],
                    methodology_type=info["methodology_type"],
                    research_question=f"[Vector-classified] {build_identity_text(doc, 220)}",
                    embed_ms=round(per_doc_ms, 2),
                    llm_ms=0.0,
                    skipped_llm=True,
                    analysis_tier="vector_only",
                )
            )

        return sorted(results, key=lambda r: r.trading_applicability_score, reverse=True)

    def close(self) -> None:
        self._client.close()


def summarize_paper_corpus(results: list[PaperClassification]) -> PaperCorpusSummary:
    """Aggregate relevant papers by primary strategy family and quantitative concepts."""
    relevant = [r for r in results if r.is_quant_relevant]
    skipped = len(results) - len(relevant)

    fam_papers: dict[str, list[PaperClassification]] = defaultdict(list)
    concept_counts: Counter[str] = Counter()

    for p in relevant:
        if p.strategy_families:
            fam_papers[p.strategy_families[0].family].append(p)
        for c in p.quant_concepts:
            concept_counts[c] += 1

    by_family = []
    for fam, items in sorted(fam_papers.items(), key=lambda kv: len(kv[1]), reverse=True):
        items_sorted = sorted(items, key=lambda x: x.trading_applicability_score, reverse=True)
        avg_app = sum(x.trading_applicability_score for x in items_sorted) / len(items_sorted)
        by_family.append(
            FamilyRollup(
                family=fam,
                paper_count=len(items_sorted),
                avg_applicability=round(avg_app, 1),
                top_titles=[x.title for x in items_sorted[:3]],
            )
        )

    return PaperCorpusSummary(
        total_papers=len(results),
        relevant_papers=len(relevant),
        skipped_noise_papers=skipped,
        by_family=by_family,
        top_concepts=concept_counts.most_common(12),
    )
