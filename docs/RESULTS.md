# Backtest results

Generated 2026-11-09T15:08:48Z by `python -m ufcpredictor backtest` (runtime 2365.1 s). Regenerated automatically by every backtest; the same numbers are shown on the *Model Performance* page.

Out-of-sample, rolling-origin evaluation: each test year is predicted by models trained only on earlier events (90-day embargo), with predictions made **60 days before each event** unless stated otherwise. 540 test events. Probabilities include an explicit *other* outcome. Candidate sets contain up to 1,200 matchups per event, so a random guess has ~0.1% top-1 accuracy.

**Selected model (lowest log loss): `ensemble`**

## Model comparison (matchup level)

| Model | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE ×1000 | Fighter top-1 | Fighter top-5 |
|---|---|---|---|---|---|---|---|---|
| **ensemble** | 5.7% | 10.6% | 15.9% | 4.705 | 0.936 | 0.057 | 15.2% | 34.3% |
| segmented | 5.6% | 10.0% | 14.6% | 4.760 | 0.935 | 0.045 | 15.7% | 34.3% |
| conditional_logit | 6.3% | 10.6% | 13.0% | 4.825 | 0.941 | 0.046 | 14.4% | 30.7% |
| lightgbm_binary | 2.8% | 8.9% | 12.2% | 4.856 | 0.950 | 0.076 | 9.6% | 29.4% |
| random_forest | 3.0% | 7.4% | 11.9% | 4.879 | 0.943 | 0.066 | 10.9% | 33.7% |
| logistic_regression | 4.4% | 8.7% | 11.1% | 4.949 | 0.945 | 0.032 | 11.9% | 30.4% |
| lightgbm_ranker | 3.2% | 7.4% | 11.1% | 4.957 | 0.953 | 0.030 | 11.3% | 30.6% |
| xgboost_ranker | 2.9% | 7.9% | 11.2% | 4.999 | 0.955 | 0.040 | 8.1% | 30.7% |
| rank_heuristic (baseline) | 0.3% | 1.0% | 1.6% | 5.856 | 0.947 | 0.014 | 4.3% | 15.2% |
| elo_baseline (baseline) | 0.0% | 0.2% | 0.4% | 5.929 | 0.946 | 0.006 | 2.4% | 14.4% |

*Fighter top-k*: at least one of the two actual headliners is among the model's k most likely headliners.

## Selected model by event type

| Event type | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| fight_night | 366 | 2.5% | 5.5% | 7.9% | 4.720 |
| numbered | 163 | 13.5% | 22.7% | 35.0% | 4.776 |
| special | 1 | 0.0% | 0.0% | 0.0% | 4.677 |
| tuf_finale | 10 | 0.0% | 0.0% | 0.0% | 2.994 |

## Numbered events (model used for numbered events: `ensemble`)

| Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| all numbered events | 163 | 13.5% | 22.7% | 35.0% | 4.776 |
| not yet announced at prediction time | 62 | 11.3% | 12.9% | 19.4% | 5.227 |
| already announced (article) | 101 | 14.9% | 28.7% | 44.6% | 4.499 |

*Not yet announced at prediction time* = the event's Wikipedia article did not yet state a main event at the cutoff: the honest measure of predicting a headliner before it is announced (what the live tracker scores).

## Selected model by era

| Era | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| 2013-2018 (FOX era) | 206 | 2.9% | 7.3% | 11.7% | 4.676 |
| 2019-2025 (ESPN era) | 295 | 7.1% | 11.9% | 17.6% | 4.802 |
| 2026+ (Paramount era, Meta rankings) | 39 | 10.3% | 17.9% | 25.6% | 4.130 |

## Selected model by prediction horizon

| Days before event | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|
| 30 | 6.3% | 13.1% | 17.2% | 4.610 |
| 60 | 5.7% | 10.6% | 15.9% | 4.705 |
| 90 | 3.1% | 8.5% | 11.3% | 4.576 |

## Candidate recall

Share of real main events whose exact pairing was in the candidate set (the rest can only be scored through the *other* outcome).

| Horizon | Pair recall | Fighter recall |
|---|---|---|
| 30 d | 77.0% | 92.8% |
| 60 d | 75.3% | 92.0% |
| 90 d | 69.5% | 90.9% |

## Ablations (conditional logit, most recent test years)

| Variant | Top-1 | Top-3 | Log loss | Numbered top-1 | Numbered top-3 | Numbered log loss |
|---|---|---|---|---|---|---|
| All features | 7.8% | 13.9% | 4.658 | 13.7% | 25.5% | 4.645 |
| Without booking/availability features (tests sensitivity to the backtest booking proxy) | 6.6% | 13.3% | 4.814 | 15.7% | 23.5% | 4.903 |
| Without official rankings (Elo-derived ranks only) | 5.4% | 10.8% | 4.806 | 13.7% | 23.5% | 4.844 |
| Without Wikipedia popularity | 7.8% | 13.9% | 4.658 | 13.7% | 25.5% | 4.645 |
| Without previous headlining history | 8.4% | 15.1% | 4.631 | 17.6% | 29.4% | 4.611 |
| Without host-country / region features | 6.0% | 13.9% | 4.644 | 13.7% | 29.4% | 4.649 |
| Without the event-article rumour/report signal | 7.2% | 12.0% | 4.586 | 11.8% | 23.5% | 4.477 |
| Without 'earned the title shot' features | 6.0% | 13.3% | 4.661 | 11.8% | 25.5% | 4.663 |

## What correlates with being booked as a headliner (fighter level)

| Factor | Correlation | Headliner rate, top 10% | bottom 10% |
|---|---|---|---|
| Named in the event's Wikipedia article | +0.177 | 8.0% | 0.2% |
| Divisional rank (0 = champion, unranked = 20) | -0.106 | 0.0% | 1.7% |
| Officially ranked | +0.089 | 1.1% | 0.0% |
| Main events in last 3 years | +0.089 | 1.2% | 0.1% |
| Elo rating | +0.083 | 1.6% | 0.0% |
| Won their last main event | +0.082 | 2.7% | 0.2% |
| Last win over a ranked fighter | +0.077 | 1.5% | 0.1% |
| Peak Elo | +0.073 | 1.3% | 0.0% |
| Last fight was a main event | +0.072 | 1.6% | 0.2% |
| Next fight listed | +0.071 | 1.7% | 0.2% |
| Strength of recent opposition | +0.070 | 1.3% | 0.0% |
| Win streak | +0.069 | 0.9% | 0.1% |
| Wins in last 5 fights | +0.066 | 1.2% | 0.0% |
| Current champion | +0.066 | 3.2% | 0.2% |
| Last fight was a title fight | +0.063 | 2.0% | 0.2% |

These are historical, out-of-sample estimates of a statistical model, not guarantees about future bookings.
