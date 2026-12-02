# Fraud Model Evaluation Report

- **Generated (UTC):** 2026-12-02T14:27:58.326469+00:00
- **Dataset:** `synthetic` (`60,000` rows, fraud rate `0.1750%`)
- **Winning Model:** `xgboost` (`sigmoid` calibration, version `xgboost-iforest-sigmoid-v1.0.0`)
- **Locked Thresholds:** `tau_challenge = 0.027373`, `tau_block = 0.050000`

## Chronological Partition Summary (Zero Overlap Verified)

| Split | Rows | Frauds | Fraud Rate | Start Timestamp | End Timestamp |
|---|---:|---:|---:|---:|---:|
| Train | 42,000 | 80 | 0.1905% | 1735689740.43 | 1738406933.76 |
| Val | 9,000 | 18 | 0.2000% | 1738407024.21 | 1738995966.41 |
| Test | 9,000 | 7 | 0.0778% | 1738996040.73 | 1739577419.92 |

## Validation Benchmark Comparison (Pre- vs. Post-Calibration)

| Candidate | Stage | PR-AUC | ROC-AUC | Recall @ 1% FPR | Brier Score | ECE |
|---|---|---:|---:|---:|---:|---:|
| `logistic_regression` | raw | 0.8706 | 0.9926 | 0.8889 | 0.004283 | 0.008000 |
| `lightgbm` | raw | 0.8351 | 0.9986 | 0.9444 | 0.000360 | 0.000373 |
| `xgboost` | raw | 0.9471 | 0.9990 | 0.9444 | 0.000224 | 0.000279 |
| `lightgbm_sigmoid` | calibrated (sigmoid) | 0.8351 | 0.9986 | 0.9444 | 0.000314 | 0.000202 |
| `lightgbm_isotonic` | calibrated (isotonic) | 0.8939 | 0.9993 | 0.9444 | 0.000270 | 0.000000 |
| `xgboost_sigmoid` | calibrated (sigmoid) | 0.9471 | 0.9990 | 0.9444 | 0.000194 | 0.000330 |
| `xgboost_isotonic` | calibrated (isotonic) | 0.9471 | 0.9995 | 0.9444 | 0.000166 | 0.000000 |

## Untouched Holdout Test Performance (Locked Model & Thresholds)

| Metric | Validation (Winner) | Holdout Test (Winner) |
|---|---:|---:|
| PR-AUC | 0.9471 | 0.9082 |
| ROC-AUC | 0.9990 | 0.9999 |
| Recall @ 1% FPR | 0.9444 | 1.0000 |
| Brier Score | 0.000194 | 0.000255 |
| ECE | 0.000330 | 0.000274 |

### Holdout Test Decision Routing & Confusion Breakdown

- **BLOCK (`>= 0.050000`):** TP = `6`, FP = `1` (Block Recall = `85.71%`, Block FPR = `0.0111%`)
- **CHALLENGE_2FA (`[0.027373, 0.050000)`):** TP = `0`, FP = `1` (Combined Flagged Recall = `85.71%`, Flagged FPR = `0.0222%`)
- **APPROVE (`< 0.027373`):** TN = `8991`, FN = `1`
- **Expected Financial Loss (Test):** `$267.00`

## Top Global Feature Importances

| Rank | Feature | Normalized Importance |
|---:|---|---:|
| 1 | `anomaly_score` | 0.3886 |
| 2 | `V1` | 0.0940 |
| 3 | `ratio_to_30d_user_avg` | 0.0928 |
| 4 | `log_amount` | 0.0920 |
| 5 | `is_high_risk_merchant` | 0.0643 |
| 6 | `V3` | 0.0516 |
| 7 | `amount` | 0.0444 |
| 8 | `merchant_category_freq` | 0.0332 |
| 9 | `V7` | 0.0192 |
| 10 | `tx_amount_avg_30d` | 0.0155 |
