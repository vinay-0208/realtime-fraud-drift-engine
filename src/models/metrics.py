"""Fraud classification metrics, Expected Calibration Error (ECE), and threshold optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

DecisionLabel = Literal["APPROVE", "CHALLENGE_2FA", "BLOCK"]


@dataclass(frozen=True, slots=True)
class ThresholdConfig:
    """Locked decision thresholds and financial cost parameters."""

    tau_challenge: float
    tau_block: float
    max_block_fpr: float = 0.01
    max_challenge_fpr: float = 0.05
    fraud_loss: float = 250.0
    false_block_cost: float = 15.0
    challenge_cost: float = 2.0
    challenge_catch_rate: float = 0.85
    model_version: str = "xgboost-iforest-sigmoid-v1.0.0"

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform bins in [0, 1]."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        mask = (y_p >= low) & (y_p <= high) if idx == n_bins - 1 else (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_t[mask]))
        conf = float(np.mean(y_p[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """Return maximum Recall (TPR) achievable while strictly keeping FPR <= max_fpr."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return 0.0

    fpr, tpr, _ = roc_curve(y_t, y_p)
    valid = fpr <= max_fpr + 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute canonical imbalanced fraud metrics: PR-AUC, ROC-AUC, Recall@FPR, Brier, ECE."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)

    has_both_classes = len(np.unique(y_t)) == 2
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else 0.0
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.0
    brier = float(brier_score_loss(y_t, y_p))
    ece = compute_ece(y_t, y_p, n_bins=n_bins)
    recall_1pct = compute_recall_at_fpr(y_t, y_p, max_fpr=max_fpr)

    return {
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "recall_at_1pct_fpr": round(recall_1pct, 6),
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
    }


def route_decision(
    risk_score: float,
    tau_challenge: float,
    tau_block: float,
) -> DecisionLabel:
    """Map calibrated probability score to APPROVE, CHALLENGE_2FA, or BLOCK."""
    if risk_score >= tau_block:
        return "BLOCK"
    if risk_score >= tau_challenge:
        return "CHALLENGE_2FA"
    return "APPROVE"


def route_decisions_batch(
    risk_scores: np.ndarray,
    tau_challenge: float,
    tau_block: float,
) -> np.ndarray:
    """Vectorized decision routing for arrays of calibrated probabilities."""
    scores = np.asarray(risk_scores, dtype=np.float64)
    return np.where(
        scores >= tau_block,
        "BLOCK",
        np.where(scores >= tau_challenge, "CHALLENGE_2FA", "APPROVE"),
    )


def optimize_decision_thresholds(
    y_val: np.ndarray,
    p_val: np.ndarray,
    fraud_loss: float = 250.0,
    false_block_cost: float = 15.0,
    challenge_cost: float = 2.0,
    challenge_catch_rate: float = 0.85,
    max_block_fpr: float = 0.01,
    max_challenge_fpr: float = 0.05,
    model_version: str = "xgboost-iforest-sigmoid-v1.0.0",
) -> ThresholdConfig:
    """Optimize `tau_block` and `tau_challenge` strictly on calibrated validation probabilities.

    - `tau_block` minimizes 2-way expected financial loss (with higher Recall as tie-breaker)
      subject to `FPR <= max_block_fpr` (default 1%).
    - `tau_challenge` minimizes 3-tier expected financial loss strictly below `tau_block`
      subject to `FPR <= max_challenge_fpr` (default 5%) and `0 < tau_challenge < tau_block < 1`.
    """
    y = np.asarray(y_val, dtype=np.int64)
    p = np.clip(np.asarray(p_val, dtype=np.float64), 0.0, 1.0)
    n_neg = max(1, int(np.sum(y == 0)))
    n_pos = max(1, int(np.sum(y == 1)))

    # Build rich candidate grid combining empirical probabilities, quantiles, and analytic cutoff
    analytic_block = false_block_cost / max(fraud_loss + false_block_cost, 1e-9)
    quantile_grid = np.quantile(p, np.linspace(0.85, 0.9995, 250))
    pos_scores = p[y == 1]
    raw_candidates = np.concatenate(
        [
            np.unique(pos_scores),
            quantile_grid,
            np.array([analytic_block, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]),
        ]
    )
    candidates = np.unique(np.clip(raw_candidates, 1e-4, 0.999))

    best_block_tau: float | None = None
    best_block_key: tuple[float, float, float] | None = None  # (loss, -recall, fpr)

    for tau in candidates:
        blocked = p >= tau
        fp = int(np.sum(blocked & (y == 0)))
        fpr = fp / n_neg
        if fpr > max_block_fpr + 1e-12:
            continue
        tp = int(np.sum(blocked & (y == 1)))
        fn = n_pos - tp
        recall = tp / n_pos
        loss = fn * fraud_loss + fp * false_block_cost
        # Minimize loss first, then maximize recall, then minimize FPR
        key = (loss, -recall, fpr)
        if best_block_key is None or key < best_block_key:
            best_block_key = key
            best_block_tau = float(tau)

    if best_block_tau is None:
        # Fallback to exact (1 - max_block_fpr) quantile of legitimate validation scores
        neg_scores = p[y == 0]
        fallback_tau = float(np.quantile(neg_scores, 1.0 - max_block_fpr)) if len(neg_scores) else 0.5
        best_block_tau = float(np.clip(fallback_tau, 0.01, 0.999))

    # Step 2: Optimize tau_challenge strictly in (0, tau_block) subject to FPR <= max_challenge_fpr
    lower_candidates = np.unique(
        np.concatenate(
            [
                candidates[candidates < best_block_tau - 1e-5],
                np.linspace(max(1e-4, best_block_tau * 0.1), best_block_tau * 0.9, 60),
            ]
        )
    )
    lower_candidates = lower_candidates[(lower_candidates > 0.0) & (lower_candidates < best_block_tau)]

    best_chal_tau: float | None = None
    best_chal_loss: float | None = None

    blocked_mask = p >= best_block_tau
    blocked_fp = int(np.sum(blocked_mask & (y == 0)))

    for tau_c in lower_candidates:
        flagged = p >= tau_c
        flagged_fp = int(np.sum(flagged & (y == 0)))
        if (flagged_fp / n_neg) > max_challenge_fpr + 1e-12:
            continue

        chal_mask = flagged & (~blocked_mask)
        approve_mask = ~flagged

        chal_tp = int(np.sum(chal_mask & (y == 1)))
        chal_fp = int(np.sum(chal_mask & (y == 0)))
        approve_fn = int(np.sum(approve_mask & (y == 1)))

        # 3-tier expected financial loss:
        # - Blocked legit: false_block_cost
        # - Challenged legit: challenge_cost
        # - Challenged fraud: residual unblocked fraud + challenge_cost
        # - Approved fraud: full fraud_loss
        tier_loss = (
            blocked_fp * false_block_cost
            + chal_fp * challenge_cost
            + chal_tp * ((1.0 - challenge_catch_rate) * fraud_loss + challenge_cost)
            + approve_fn * fraud_loss
        )
        if best_chal_loss is None or tier_loss < best_chal_loss:
            best_chal_loss = tier_loss
            best_chal_tau = float(tau_c)

    if best_chal_tau is None or not (0.0 < best_chal_tau < best_block_tau):
        best_chal_tau = float(max(1e-5, best_block_tau * 0.35))

    return ThresholdConfig(
        tau_challenge=round(best_chal_tau, 6),
        tau_block=round(best_block_tau, 6),
        max_block_fpr=float(max_block_fpr),
        max_challenge_fpr=float(max_challenge_fpr),
        fraud_loss=float(fraud_loss),
        false_block_cost=float(false_block_cost),
        challenge_cost=float(challenge_cost),
        challenge_catch_rate=float(challenge_catch_rate),
        model_version=model_version,
    )


def evaluate_threshold_routing(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: ThresholdConfig,
) -> dict[str, float | int]:
    """Compute confusion matrix and business economics under locked thresholds."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n_total = max(1, len(y))
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))

    block = p >= thresholds.tau_block
    challenge = (p >= thresholds.tau_challenge) & (~block)
    approve = ~block & ~challenge

    tp_block = int(np.sum(block & (y == 1)))
    fp_block = int(np.sum(block & (y == 0)))
    tp_challenge = int(np.sum(challenge & (y == 1)))
    fp_challenge = int(np.sum(challenge & (y == 0)))
    fn_approve = int(np.sum(approve & (y == 1)))
    tn_approve = int(np.sum(approve & (y == 0)))

    expected_loss = (
        fp_block * thresholds.false_block_cost
        + fp_challenge * thresholds.challenge_cost
        + tp_challenge
        * ((1.0 - thresholds.challenge_catch_rate) * thresholds.fraud_loss + thresholds.challenge_cost)
        + fn_approve * thresholds.fraud_loss
    )

    return {
        "total_samples": int(len(y)),
        "total_frauds": int(np.sum(y == 1)),
        "total_legit": int(np.sum(y == 0)),
        "tp_block": tp_block,
        "fp_block": fp_block,
        "tp_challenge": tp_challenge,
        "fp_challenge": fp_challenge,
        "fn_approve": fn_approve,
        "tn_approve": tn_approve,
        "block_rate": round((tp_block + fp_block) / n_total, 6),
        "challenge_rate": round((tp_challenge + fp_challenge) / n_total, 6),
        "approve_rate": round((tn_approve + fn_approve) / n_total, 6),
        "block_fpr": round(fp_block / n_neg, 6),
        "block_recall": round(tp_block / n_pos, 6),
        "block_precision": round(tp_block / max(1, tp_block + fp_block), 6),
        "flagged_fpr": round((fp_block + fp_challenge) / n_neg, 6),
        "flagged_recall": round((tp_block + tp_challenge) / n_pos, 6),
        "expected_financial_loss": round(float(expected_loss), 2),
    }
