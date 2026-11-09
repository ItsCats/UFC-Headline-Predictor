# Backtest results

Generated 2026-11-09T06:05:31Z by `python -m ufcpredictor backtest` (runtime 2150.0 s). Regenerated automatically by every backtest; the same numbers are shown on the *Model Performance* page.

Out-of-sample, rolling-origin evaluation: each test year is predicted by models trained only on earlier events (90-day embargo), with predictions made **60 days before each event** unless stated otherwise. 540 test events. Probabilities include an explicit *other* outcome. Candidate sets contain up to 1,200 matchups per event, so a random guess has ~0.1% top-1 accuracy.

**Selected model (lowest log loss): `ensemble`**

## Model comparison (matchup level)

| Model | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE ×1000 | Fighter top-1 | Fighter top-5 |
|---|---|---|---|---|---|---|---|---|
| **ensemble** | 4.1% | 10.6% | 15.0% | 4.691 | 0.932 | 0.044 | 13.5% | 33.0% |
| conditional_logit | 5.2% | 10.4% | 12.6% | 4.791 | 0.934 | 0.055 | 13.5% | 31.1% |
| random_forest | 2.6% | 7.0% | 12.0% | 4.873 | 0.939 | 0.058 | 9.4% | 30.4% |
| lightgbm_binary | 3.0% | 6.9% | 10.4% | 4.906 | 0.947 | 0.090 | 8.9% | 26.9% |
| logistic_regression | 3.5% | 7.4% | 9.6% | 4.967 | 0.940 | 0.033 | 10.0% | 27.0% |
| xgboost_ranker | 3.2% | 7.9% | 11.0% | 4.976 | 0.947 | 0.043 | 10.2% | 30.9% |
| lightgbm_ranker | 3.1% | 6.4% | 9.5% | 4.995 | 0.949 | 0.024 | 9.6% | 31.9% |
| rank_heuristic (baseline) | 0.3% | 1.0% | 1.6% | 5.847 | 0.945 | 0.015 | 4.3% | 14.8% |
| elo_baseline (baseline) | 0.0% | 0.2% | 0.4% | 5.925 | 0.945 | 0.007 | 2.8% | 14.8% |

*Fighter top-k*: at least one of the two actual headliners is among the model's k most likely headliners.

## Selected model by event type

| Event type | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| fight_night | 366 | 1.9% | 6.3% | 7.7% | 4.712 |
| numbered | 163 | 9.2% | 20.9% | 32.5% | 4.757 |
| special | 1 | 0.0% | 0.0% | 0.0% | 4.334 |
| tuf_finale | 10 | 0.0% | 0.0% | 0.0% | 2.920 |

## Selected model by era

| Era | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| 2013-2018 (FOX era) | 206 | 0.5% | 6.3% | 9.7% | 4.697 |
| 2019-2025 (ESPN era) | 295 | 6.8% | 12.2% | 17.6% | 4.772 |
| 2026+ (Paramount era, Meta rankings) | 39 | 2.6% | 20.5% | 23.1% | 4.052 |

## Selected model by prediction horizon

| Days before event | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|
| 30 | 5.6% | 12.2% | 17.6% | 4.647 |
| 60 | 4.1% | 10.6% | 15.0% | 4.691 |
| 90 | 3.0% | 6.9% | 10.9% | 4.640 |

## Candidate recall

Share of real main events whose exact pairing was in the candidate set (the rest can only be scored through the *other* outcome).

| Horizon | Pair recall | Fighter recall |
|---|---|---|
| 30 d | 77.3% | 92.9% |
| 60 d | 73.8% | 91.9% |
| 90 d | 69.2% | 90.1% |

## Ablations (conditional logit, most recent test years)

| Variant | Top-1 | Top-3 | Log loss |
|---|---|---|---|
| All features | 5.4% | 12.7% | 4.554 |
| Without booking/availability features (tests sensitivity to the backtest booking proxy) | 4.2% | 10.8% | 4.716 |
| Without official rankings (Elo-derived ranks only) | 4.2% | 10.2% | 4.737 |
| Without Wikipedia popularity | 5.4% | 12.7% | 4.554 |
| Without previous headlining history | 7.8% | 12.7% | 4.532 |
| Without host-country / region features | 6.0% | 11.4% | 4.538 |

## What correlates with being booked as a headliner (fighter level)

| Factor | Correlation | Headliner rate, top 10% | bottom 10% |
|---|---|---|---|
| Divisional rank (0 = champion, unranked = 20) | -0.106 | 0.0% | 1.7% |
| Officially ranked | +0.089 | 1.1% | 0.0% |
| Main events in last 3 years | +0.089 | 1.2% | 0.1% |
| Elo rating | +0.083 | 1.6% | 0.0% |
| Peak Elo | +0.073 | 1.3% | 0.0% |
| Last fight was a main event | +0.072 | 1.6% | 0.2% |
| Next fight listed | +0.071 | 1.7% | 0.2% |
| Strength of recent opposition | +0.070 | 1.3% | 0.0% |
| Win streak | +0.069 | 0.9% | 0.1% |
| Wins in last 5 fights | +0.066 | 1.2% | 0.0% |
| Current champion | +0.066 | 3.2% | 0.2% |
| Last fight was a title fight | +0.063 | 2.0% | 0.2% |
| Elo rank in division | -0.061 | 0.0% | 1.7% |
| Previous main events | +0.057 | 1.2% | 0.1% |
| 5-round fights | +0.057 | 1.2% | 0.1% |

These are historical, out-of-sample estimates of a statistical model, not guarantees about future bookings.
