"""Pre-initialized TreeSHAP compliance reason-code extractor (< 3.5ms single-row)."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap

from src.api.schemas import DirectionType, ReasonCode


def _format_compliance_description(
    feature: str,
    value: float,
    direction: DirectionType,
    shap_impact: float | None = None,
) -> str:
    """Map technical feature + value + SHAP direction to a clear regulatory explanation."""
    if shap_impact is not None and shap_impact == 0.0:
        return f"Feature '{feature}' (value={value:.3f}) has neutral impact on predicted fraud risk"

    elevated = direction == "increases_risk"

    if feature == "ratio_to_30d_user_avg":
        if elevated:
            if value > 1.0:
                return f"Transaction amount is {value:.2f}x above 30-day entity average"
            return (
                f"Transaction amount ({value:.2f}x of 30-day entity average) "
                "contributes to elevated risk"
            )
        return f"Transaction amount ({value:.2f}x 30-day average) aligns with normal spend"
    if feature == "tx_count_10m":
        return (
            f"{int(round(value))} prior transactions attempted within 10-minute window"
            if elevated
            else f"Low recent transaction velocity ({int(round(value))} in 10m)"
        )
    if feature == "tx_count_1h":
        return (
            f"{int(round(value))} prior transactions observed in the last 1 hour"
            if elevated
            else f"Normal 1-hour transaction frequency ({int(round(value))} txns)"
        )
    if feature == "tx_amount_sum_1h":
        return (
            f"Cumulative 1-hour spend reached ${value:,.2f}"
            if elevated
            else f"Moderate cumulative 1-hour spend (${value:,.2f})"
        )
    if feature == "anomaly_score":
        return (
            f"Multivariate behavior profile deviates strongly from baseline (z={value:.2f})"
            if elevated
            else f"Multivariate behavior profile consistent with baseline (z={value:.2f})"
        )
    if feature == "is_high_risk_merchant":
        if value >= 0.5:
            return (
                "Merchant category carries elevated fraud chargeback risk"
                if elevated
                else "High-risk merchant category offset by lower-risk transaction context"
            )
        return (
            "Merchant category interaction slightly increases risk in this context"
            if elevated
            else "Standard low-risk merchant category lowers fraud risk"
        )
    if feature == "merchant_tx_count_1h":
        verb = "increases" if elevated else "decreases"
        return (
            f"Merchant processed {int(round(value))} transactions in the prior hour "
            f"({verb} risk)"
        )
    if feature == "device_tx_count_1h":
        verb = "increases" if elevated else "decreases"
        return (
            f"Device initiated {int(round(value))} transactions in the prior hour "
            f"({verb} risk)"
        )
    if feature == "time_since_last_tx_sec":
        return (
            f"Time since prior transaction ({value:.1f}s) increases fraud risk"
            if elevated
            else f"Time since prior transaction ({value:.0f}s) matches typical cadence"
        )
    if feature in {"amount", "log_amount"}:
        return (
            f"Transaction amount profile ({value:.2f}) increases fraud risk"
            if elevated
            else f"Transaction amount profile ({value:.2f}) lowers fraud risk"
        )
    if feature == "is_cold_start":
        if value >= 0.5:
            return (
                "Entity has no prior 30-day history (cold-start profile increases risk)"
                if elevated
                else "Cold-start entity profile decreases predicted risk in this context"
            )
        return (
            "Established entity history contributes to elevated risk in this context"
            if elevated
            else "Established entity with prior 30-day history lowers fraud risk"
        )

    verb = "increases" if elevated else "decreases"
    return f"Feature '{feature}' (value={value:.3f}) {verb} predicted fraud risk"


class TreeShapReasonExtractor:
    """Fast single-row TreeSHAP attribution wrapper pre-initialized during API lifespan."""

    def __init__(self, base_booster: Any, feature_names: list[str]) -> None:
        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(base_booster)
        # Warm up C++ explainer buffers once during startup
        warmup = np.zeros((1, len(self.feature_names)), dtype=np.float32)
        _ = self._compute_row_shap(warmup)

    def _compute_row_shap(self, x_row: np.ndarray) -> np.ndarray:
        """Compute 1D float64 SHAP vector (length F) for a single (1, F) input row."""
        raw = self._explainer.shap_values(x_row)
        if isinstance(raw, list):
            # Binary classifiers on older SHAP/LightGBM return [neg_class, pos_class]
            arr = np.asarray(raw[1] if len(raw) > 1 else raw[0], dtype=np.float64)
        else:
            arr = np.asarray(raw, dtype=np.float64)

        if arr.ndim == 3:
            # Shape (1, F, 2) -> positive class slice
            return arr[0, :, -1]
        if arr.ndim == 2:
            return arr[0]
        return arr.reshape(-1)

    def extract_top_k(
        self,
        x_row: np.ndarray,
        k: int = 3,
        prefer_positive: bool = True,
    ) -> list[ReasonCode]:
        """Return top-k SHAP contributors formatted for compliance reason codes.

        When `prefer_positive=True` (adverse actions: BLOCK / CHALLENGE_2FA), positive
        risk-increasing contributors are prioritized first, followed by highest magnitude
        contributors if fewer than `k` positive drivers exist.
        """
        arr = np.asarray(x_row, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        shap_vec = self._compute_row_shap(arr)
        values = arr[0]
        n_feats = len(self.feature_names)
        k_clamped = min(max(1, k), n_feats)

        if prefer_positive:
            pos_idx = [i for i in range(n_feats) if shap_vec[i] > 0.0]
            pos_idx.sort(key=lambda i: -float(shap_vec[i]))
            neg_idx = [i for i in range(n_feats) if shap_vec[i] < 0.0]
            neg_idx.sort(key=lambda i: -abs(float(shap_vec[i])))
            zero_idx = [i for i in range(n_feats) if shap_vec[i] == 0.0]
            ranked = (pos_idx + neg_idx + zero_idx)[:k_clamped]
        else:
            ranked = sorted(range(n_feats), key=lambda i: -abs(float(shap_vec[i])))[:k_clamped]

        reasons: list[ReasonCode] = []
        for idx in ranked:
            feat_name = self.feature_names[idx]
            val = float(values[idx])
            impact = float(shap_vec[idx])
            direction: DirectionType = "increases_risk" if impact > 0.0 else "decreases_risk"
            reasons.append(
                ReasonCode(
                    feature=feat_name,
                    value=round(val, 4),
                    shap_impact=round(impact, 4),
                    direction=direction,
                    description=_format_compliance_description(
                        feat_name, val, direction, shap_impact=impact
                    ),
                )
            )
        return reasons
