# Backtest results

Generated 2026-11-10T00:28:21Z by `python -m ufcpredictor backtest` (runtime 2581.9 s). Regenerated automatically by every backtest; the same numbers are shown on the *Model Performance* page.

Out-of-sample, rolling-origin evaluation: each test year is predicted by models trained only on earlier events (90-day embargo), with predictions made **60 days before each event** unless stated otherwise. 540 test events. Probabilities include an explicit *other* outcome. Candidate sets contain up to 1,200 matchups per event, so a random guess has ~0.1% top-1 accuracy or less.

**Selected model (lowest log loss): `ensemble`**

## Model comparison (matchup level)

| Model | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE ×1000 | Fighter top-1 | Fighter top-5 |
|---|---|---|---|---|---|---|---|---|
| **ensemble** | 6.1% | 11.3% | 14.6% | 4.724 | 0.934 | 0.061 | 15.9% | 34.6% |
| segmented | 6.5% | 11.3% | 14.1% | 4.800 | 0.935 | 0.054 | 16.7% | 34.3% |
| conditional_logit | 6.3% | 10.4% | 13.5% | 4.852 | 0.940 | 0.049 | 16.1% | 32.0% |
| lightgbm_binary | 2.2% | 7.8% | 12.0% | 4.910 | 0.953 | 0.083 | 9.1% | 31.3% |
| random_forest | 3.0% | 8.5% | 11.5% | 4.933 | 0.948 | 0.070 | 11.7% | 31.7% |
| logistic_regression | 4.1% | 8.5% | 11.1% | 4.987 | 0.946 | 0.033 | 10.7% | 30.2% |
| xgboost_ranker | 3.2% | 7.5% | 11.9% | 5.025 | 0.959 | 0.055 | 11.1% | 33.1% |
| lightgbm_ranker | 1.9% | 7.0% | 9.2% | 5.043 | 0.956 | 0.020 | 8.9% | 27.2% |
| rank_heuristic (baseline) | 0.3% | 1.0% | 1.6% | 5.915 | 0.952 | 0.013 | 4.6% | 15.2% |
| elo_baseline (baseline) | 0.0% | 0.2% | 0.4% | 5.984 | 0.951 | 0.005 | 3.1% | 14.4% |

*Fighter top-k*: at least one of the two actual headliners is among the model's k most likely headliners.

## Selected model by event type

| Event type | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| fight_night | 366 | 2.7% | 5.5% | 7.7% | 4.782 |
| numbered | 163 | 14.1% | 25.2% | 30.7% | 4.665 |
| special | 1 | 0.0% | 0.0% | 100.0% | 4.019 |
| tuf_finale | 10 | 0.0% | 0.0% | 0.0% | 3.620 |

## Numbered events (model used for numbered events: `ensemble`)

| Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| all numbered events | 163 | 14.1% | 25.2% | 30.7% | 4.665 |
| not yet announced at prediction time | 62 | 8.1% | 12.9% | 17.7% | 5.084 |
| already announced (article) | 101 | 17.8% | 32.7% | 38.6% | 4.408 |

*Not yet announced at prediction time* = the event's Wikipedia article did not yet state a main event at the cutoff: the honest measure of predicting a headliner before it is announced (what the live tracker scores).

## Selected model by era

| Era | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| 2013-2018 (FOX era) | 206 | 3.4% | 5.8% | 10.7% | 4.838 |
| 2019-2025 (ESPN era) | 295 | 7.8% | 13.9% | 15.9% | 4.739 |
| 2026+ (Paramount era, Meta rankings) | 39 | 7.7% | 20.5% | 25.6% | 4.010 |

## Selected model by prediction horizon

| Days before event | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|
| 30 | 7.4% | 13.3% | 19.1% | 4.667 |
| 60 | 6.1% | 11.3% | 14.6% | 4.724 |
| 90 | 3.7% | 8.7% | 12.0% | 4.583 |

## Candidate recall

Share of real main events whose exact pairing was in the candidate set (the rest can only be scored through the *other* outcome).

| Horizon | Pair recall | Fighter recall |
|---|---|---|
| 30 d | 78.8% | 93.5% |
| 60 d | 76.1% | 92.7% |
| 90 d | 69.8% | 91.3% |

## Ablations (conditional logit, most recent test years)

| Variant | Top-1 | Top-3 | Log loss | Numbered top-1 | Numbered top-3 | Numbered log loss |
|---|---|---|---|---|---|---|
| All features | 7.8% | 15.7% | 4.450 | 13.7% | 33.3% | 4.462 |
| Without booking/availability features (tests sensitivity to the backtest booking proxy) | 7.2% | 14.5% | 4.559 | 15.7% | 29.4% | 4.683 |
| Without official rankings (Elo-derived ranks only) | 6.6% | 11.4% | 4.588 | 17.6% | 25.5% | 4.676 |
| Without Wikipedia popularity | 7.8% | 15.7% | 4.450 | 13.7% | 33.3% | 4.462 |
| Without previous headlining history | 9.0% | 15.1% | 4.432 | 17.6% | 33.3% | 4.457 |
| Without host-country / region features | 7.2% | 14.5% | 4.442 | 13.7% | 33.3% | 4.458 |
| Without the event-article rumour/report signal | 7.2% | 15.7% | 4.366 | 13.7% | 29.4% | 4.271 |
| Without UFC Apex venue features | 7.2% | 15.1% | 4.541 | 13.7% | 31.4% | 4.508 |
| Without 'earned the title shot' features | 6.6% | 14.5% | 4.458 | 11.8% | 29.4% | 4.489 |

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
