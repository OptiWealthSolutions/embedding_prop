"""Supervised multi-head trader calibration over Qwen3-Embedding semantic projections."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np

from .schemas import ContentDepth, Direction


class _RidgeHead:
    """Closed-form L2-regularized linear head `(X^T X + lam I)^-1 X^T y`."""

    def __init__(self, l2_reg: float = 0.5) -> None:
        self.l2_reg = l2_reg
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_RidgeHead":
        arr = np.asarray(X, dtype=np.float32)
        target = np.asarray(y, dtype=np.float32)
        self.bias = float(np.mean(target))
        y_centered = target - self.bias
        dim = arr.shape[1]
        gram = arr.T @ arr + self.l2_reg * np.eye(dim, dtype=np.float32)
        self.weights = np.linalg.solve(gram, arr.T @ y_centered)
        return self

    def predict(self, X: np.ndarray, clip_range: tuple[float, float] | None = None) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Head must be fit before calling predict")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        preds = arr @ self.weights + self.bias
        if clip_range is not None:
            preds = np.clip(preds, clip_range[0], clip_range[1])
        return preds.astype(np.float32)


@dataclass
class SupervisedPrediction:
    """Zero-LLM supervised prediction from Qwen3-Embedding anchor projections."""

    importance_score: float
    sentiment_score: float
    sentiment_label: Direction
    relevance_prob: float
    is_relevant: bool


def build_semantic_features(
    router,
    doc_vecs: np.ndarray,
    sources: Sequence[str],
    content_depths: Sequence[ContentDepth],
) -> tuple[np.ndarray, np.ndarray]:
    """Project 256d Qwen embeddings onto compact interpretable financial/sentiment axes."""
    from .embedder import _source_tier_bonus, l2_normalize

    vecs = l2_normalize(doc_vecs)
    imp_rows: list[np.ndarray] = []
    sent_rows: list[np.ndarray] = []

    for vec, src, depth in zip(vecs, sources, content_depths):
        pos_s = router.pos_vecs @ vec
        neg_s = router.neg_vecs @ vec
        imp_margin = float((router.high_impact_vec @ vec) - (router.routine_vec @ vec))
        bull = float(router.bullish_vec @ vec)
        bear = float(router.bearish_vec @ vec)
        tier = _source_tier_bonus(src) / 10.0
        depth_flag = 1.0 if depth == "full_text" else 0.0

        imp_rows.append(
            np.concatenate(
                [pos_s, neg_s, np.array([imp_margin, bull - bear, tier, depth_flag], dtype=np.float32)]
            )
        )
        sent_rows.append(
            np.array(
                [bull - bear, bull, bear, float(np.max(pos_s) - np.max(neg_s))],
                dtype=np.float32,
            )
        )

    return np.asarray(imp_rows, dtype=np.float32), np.asarray(sent_rows, dtype=np.float32)


class SupervisedTraderHead:
    """Three supervised Ridge heads over low-dimensional Qwen3 semantic projections."""

    def __init__(
        self,
        imp_l2: float = 0.5,
        sent_l2: float = 0.05,
        rel_l2: float = 0.5,
        relevance_threshold: float = 0.5,
    ) -> None:
        self.imp_l2 = imp_l2
        self.sent_l2 = sent_l2
        self.rel_l2 = rel_l2
        self.relevance_threshold = relevance_threshold
        self.importance_head = _RidgeHead(l2_reg=imp_l2)
        self.sentiment_head = _RidgeHead(l2_reg=sent_l2)
        self.relevance_head = _RidgeHead(l2_reg=rel_l2)

    def fit(
        self,
        F_imp: np.ndarray,
        F_sent: np.ndarray,
        y_importance: np.ndarray,
        y_sentiment: np.ndarray,
        y_relevant: np.ndarray,
    ) -> "SupervisedTraderHead":
        """Fit all three linear heads on projected semantic features."""
        self.importance_head.fit(F_imp, np.asarray(y_importance, dtype=np.float32))
        self.sentiment_head.fit(F_sent, np.asarray(y_sentiment, dtype=np.float32))
        self.relevance_head.fit(F_imp, np.asarray(y_relevant, dtype=np.float32))
        return self

    def predict_batch(self, F_imp: np.ndarray, F_sent: np.ndarray) -> list[SupervisedPrediction]:
        """Predict importance, directional sentiment, and relevance for a batch."""
        imps = self.importance_head.predict(F_imp, clip_range=(0.0, 100.0))
        sents = self.sentiment_head.predict(F_sent, clip_range=(-1.0, 1.0))
        rels = self.relevance_head.predict(F_imp, clip_range=(0.0, 1.0))

        out: list[SupervisedPrediction] = []
        for imp, sent, rel in zip(imps, sents, rels):
            s_val = round(float(sent), 3)
            if s_val >= 0.12:
                lbl: Direction = "bullish"
            elif s_val <= -0.12:
                lbl = "bearish"
            else:
                lbl = "neutral"
            r_val = round(float(rel), 3)
            is_rel = r_val >= self.relevance_threshold and float(imp) >= 22.0
            out.append(
                SupervisedPrediction(
                    importance_score=round(float(imp), 1),
                    sentiment_score=s_val if is_rel else 0.0,
                    sentiment_label=lbl if is_rel else "neutral",
                    relevance_prob=r_val,
                    is_relevant=is_rel,
                )
            )
        return out

    def predict_one(self, f_imp: np.ndarray, f_sent: np.ndarray) -> SupervisedPrediction:
        return self.predict_batch(
            np.asarray(f_imp, dtype=np.float32).reshape(1, -1),
            np.asarray(f_sent, dtype=np.float32).reshape(1, -1),
        )[0]

    def cross_validate(
        self,
        F_imp: np.ndarray,
        F_sent: np.ndarray,
        y_importance: np.ndarray,
        y_sentiment: np.ndarray,
        y_relevant: np.ndarray,
        n_folds: int = 5,
        seed: int = 42,
    ) -> list[SupervisedPrediction]:
        """Return strictly out-of-sample (OOF) predictions across `n_folds` folds."""
        n = len(F_imp)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_folds)

        oof: list[SupervisedPrediction | None] = [None] * n
        for test_idx in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_idx] = False
            fold_model = SupervisedTraderHead(
                imp_l2=self.imp_l2,
                sent_l2=self.sent_l2,
                rel_l2=self.rel_l2,
                relevance_threshold=self.relevance_threshold,
            )
            fold_model.fit(
                F_imp[train_mask],
                F_sent[train_mask],
                y_importance[train_mask],
                y_sentiment[train_mask],
                y_relevant[train_mask],
            )
            preds = fold_model.predict_batch(F_imp[test_idx], F_sent[test_idx])
            for idx, pred in zip(test_idx, preds):
                oof[int(idx)] = pred

        return [p for p in oof if p is not None]

    def save(self, path: str | Path) -> Path:
        """Persist trained linear head weights cleanly in compressed `.npz`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if (
            self.importance_head.weights is None
            or self.sentiment_head.weights is None
            or self.relevance_head.weights is None
        ):
            raise RuntimeError("Cannot save unfitted SupervisedTraderHead")

        np.savez_compressed(
            out,
            imp_l2=np.array([self.imp_l2], dtype=np.float32),
            sent_l2=np.array([self.sent_l2], dtype=np.float32),
            rel_l2=np.array([self.rel_l2], dtype=np.float32),
            relevance_threshold=np.array([self.relevance_threshold], dtype=np.float32),
            imp_w=self.importance_head.weights,
            imp_b=np.array([self.importance_head.bias], dtype=np.float32),
            sent_w=self.sentiment_head.weights,
            sent_b=np.array([self.sentiment_head.bias], dtype=np.float32),
            rel_w=self.relevance_head.weights,
            rel_b=np.array([self.relevance_head.bias], dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SupervisedTraderHead":
        """Load trained linear head weights from `.npz`."""
        with np.load(path) as npz:
            inst = cls(
                imp_l2=float(npz["imp_l2"][0]),
                sent_l2=float(npz["sent_l2"][0]),
                rel_l2=float(npz["rel_l2"][0]),
                relevance_threshold=float(npz["relevance_threshold"][0]),
            )
            inst.importance_head.weights = npz["imp_w"].astype(np.float32)
            inst.importance_head.bias = float(npz["imp_b"][0])
            inst.sentiment_head.weights = npz["sent_w"].astype(np.float32)
            inst.sentiment_head.bias = float(npz["sent_b"][0])
            inst.relevance_head.weights = npz["rel_w"].astype(np.float32)
            inst.relevance_head.bias = float(npz["rel_b"][0])
        return inst
