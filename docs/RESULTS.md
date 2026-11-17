# Backtest results

Generated 2026-11-11T00:05:09Z by `python -m ufcpredictor backtest` (runtime 1915.5 s). Regenerated automatically by every backtest; the same numbers are shown on the *Model Performance* page.

Out-of-sample, rolling-origin evaluation: each test year is predicted by models trained only on earlier events (90-day embargo), with predictions made **60 days before each event** unless stated otherwise. 540 test events. Probabilities include an explicit *other* outcome. Candidate sets contain up to 1,200 matchups per event, so a random guess has ~0.1% top-1 accuracy or less.

**Selected model (lowest log loss): `ensemble`**

## Headline: events whose main event was not yet public at prediction time

The honest measure of predicting a headliner *before* it is known, and what the live tracker scores: the event's Wikipedia article did not yet state the main event **and** the rankings did not yet list the two fighters as each other's next fight at the cutoff.

| Days before event | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| 30 | 241 | 1.2% | 2.5% | 6.6% | 4.817 |
| 60 | 359 | 1.9% | 3.3% | 5.3% | 4.840 |
| 90 | 467 | 2.1% | 5.6% | 7.1% | 4.533 |
| 120 | 531 | 1.5% | 4.5% | 6.8% | 4.597 |
| 150 | 538 | 1.7% | 3.5% | 4.6% | 4.537 |

### Known vs not yet known, by event type (60 days before)

| Event type | Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|---|
| all | not yet announced or listed at prediction time | 359 | 1.9% | 3.3% | 5.3% | 4.840 |
| all | already announced (article) or listed (rankings) | 181 | 35.9% | 51.4% | 63.5% | 3.684 |
| numbered | not yet announced or listed at prediction time | 57 | 7.0% | 12.3% | 14.0% | 5.861 |
| numbered | already announced (article) or listed (rankings) | 106 | 33.0% | 41.5% | 54.7% | 3.880 |
| fight night | not yet announced or listed at prediction time | 292 | 1.0% | 1.7% | 3.8% | 4.707 |
| fight night | already announced (article) or listed (rankings) | 74 | 39.2% | 64.9% | 75.7% | 3.432 |

## Model comparison (matchup level, all events)

| Model | Top-1 | Top-3 | Top-5 | Log loss | Brier | ECE ×1000 | Fighter top-1 | Fighter top-5 |
|---|---|---|---|---|---|---|---|---|
| **ensemble** | 13.3% | 19.4% | 24.8% | 4.453 | 0.911 | 0.037 | 18.9% | 40.0% |
| segmented | 12.2% | 19.8% | 23.5% | 4.503 | 0.910 | 0.056 | 18.1% | 40.0% |
| conditional_logit | 13.3% | 18.9% | 22.2% | 4.547 | 0.907 | 0.056 | 18.1% | 35.2% |
| logistic_regression | 10.4% | 16.7% | 19.6% | 4.663 | 0.923 | 0.036 | 14.4% | 32.2% |
| lightgbm_binary | 8.0% | 14.1% | 18.9% | 4.733 | 0.948 | 0.098 | 13.1% | 32.6% |
| lightgbm_ranker | 7.6% | 13.6% | 17.3% | 4.850 | 0.944 | 0.053 | 14.4% | 34.8% |
| xgboost_ranker | 9.6% | 16.0% | 19.1% | 4.875 | 0.968 | 0.106 | 15.9% | 34.8% |
| random_forest | 4.1% | 10.9% | 14.4% | 4.877 | 0.944 | 0.046 | 13.1% | 32.2% |
| rank_heuristic (baseline) | 0.3% | 1.0% | 1.5% | 6.017 | 0.954 | 0.030 | 3.7% | 14.4% |
| elo_baseline (baseline) | 0.0% | 0.2% | 0.4% | 6.053 | 0.953 | 0.032 | 3.0% | 15.2% |

*Fighter top-k*: at least one of the two actual headliners is among the model's k most likely headliners.

## Selected model by event type

| Event type | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| fight_night | 366 | 8.7% | 14.5% | 18.3% | 4.449 |
| numbered | 163 | 23.9% | 31.3% | 40.5% | 4.572 |
| special | 1 | 100.0% | 100.0% | 100.0% | 1.556 |
| tuf_finale | 10 | 0.0% | 0.0% | 0.0% | 2.905 |

## Numbered events (model used for numbered events: `ensemble`)

| Subset | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| all numbered events | 163 | 23.9% | 31.3% | 40.5% | 4.572 |
| not yet announced or listed at prediction time | 57 | 7.0% | 12.3% | 14.0% | 5.861 |
| already announced (article) or listed (rankings) | 106 | 33.0% | 41.5% | 54.7% | 3.880 |

*Not yet announced or listed* = at the cutoff the event's Wikipedia article did not yet state a main event and the rankings did not list the pairing as each other's next fight: the honest measure of predicting a headliner before it is known (what the live tracker scores).

## Selected model by era

| Era | Events | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|---|
| 2013-2018 (FOX era) | 206 | 2.4% | 5.3% | 10.7% | 4.807 |
| 2019-2025 (ESPN era) | 295 | 19.0% | 26.4% | 32.5% | 4.398 |
| 2026+ (Paramount era, Meta rankings) | 39 | 28.2% | 41.0% | 41.0% | 2.997 |

## Selected model by prediction horizon

| Days before event | Top-1 | Top-3 | Top-5 | Log loss |
|---|---|---|---|---|
| 30 | 19.3% | 28.3% | 36.3% | 4.153 |
| 60 | 13.3% | 19.4% | 24.8% | 4.453 |
| 90 | 4.3% | 9.1% | 11.1% | 4.545 |
| 120 | 1.9% | 5.0% | 7.4% | 4.593 |
| 150 | 1.7% | 3.5% | 4.6% | 4.541 |

## Candidate recall

Share of real main events whose exact pairing was in the candidate set (the rest can only be scored through the *other* outcome).

| Horizon | Pair recall | Fighter recall |
|---|---|---|
| 30 d | 80.6% | 93.7% |
| 60 d | 76.0% | 93.0% |
| 90 d | 69.1% | 91.7% |
| 120 d | 64.9% | 90.7% |
| 150 d | 62.7% | 90.1% |

## Ablations (conditional logit, most recent test years, 60 days before)

| Variant | Top-1 | Top-3 | Log loss | Not yet known: top-1 | top-3 | log loss | Numbered top-1 | Numbered top-3 | Numbered log loss |
|---|---|---|---|---|---|---|---|---|---|
| All features | 28.3% | 39.2% | 3.620 | 1.2% | 3.5% | 4.887 | 47.1% | 52.9% | 3.709 |
| Without booking/availability features (tests sensitivity to the backtest booking proxy) | 24.7% | 36.7% | 3.780 | 1.2% | 2.3% | 4.985 | 47.1% | 54.9% | 3.797 |
| Without official rankings (Elo-derived ranks only) | 29.5% | 39.2% | 3.594 | 1.2% | 2.3% | 4.911 | 47.1% | 54.9% | 3.717 |
| Without Wikipedia popularity | 28.3% | 39.2% | 3.620 | 1.2% | 3.5% | 4.887 | 47.1% | 52.9% | 3.709 |
| Without previous headlining history | 28.3% | 39.8% | 3.595 | 1.2% | 3.5% | 4.858 | 47.1% | 54.9% | 3.689 |
| Without host-country / region features | 26.5% | 39.2% | 3.620 | 2.3% | 3.5% | 4.929 | 49.0% | 52.9% | 3.691 |
| Without the event-article rumour/report signal | 26.5% | 39.2% | 3.518 | 1.2% | 2.3% | 4.714 | 41.2% | 52.9% | 3.410 |
| Without UFC Apex venue features | 28.9% | 39.2% | 3.668 | 1.2% | 3.5% | 4.956 | 47.1% | 52.9% | 3.740 |
| Without 'earned the title shot' features | 28.9% | 39.2% | 3.635 | 1.2% | 3.5% | 4.917 | 47.1% | 52.9% | 3.728 |
| Without the rankings 'next fight' event/opponent features | 8.4% | 17.5% | 4.548 | 3.5% | 4.7% | 4.573 | 13.7% | 35.3% | 4.389 |

## What correlates with being booked as a headliner (fighter level)

| Factor | Correlation | Headliner rate, top 10% | bottom 10% |
|---|---|---|---|
| Named in the event's Wikipedia article | +0.184 | 8.6% | 0.2% |
| Next fight listed: this event | +0.116 | 17.7% | 0.2% |
| Divisional rank (0 = champion, unranked = 20) | -0.104 | 0.0% | 1.7% |
| Main events in last 3 years | +0.089 | 1.2% | 0.1% |
| Officially ranked | +0.087 | 1.1% | 0.0% |
| Elo rating | +0.082 | 1.6% | 0.0% |
| Won their last main event | +0.079 | 2.6% | 0.2% |
| Last win over a ranked fighter | +0.074 | 1.5% | 0.1% |
| Peak Elo | +0.073 | 1.3% | 0.0% |
| Last fight was a main event | +0.072 | 1.6% | 0.2% |
| Strength of recent opposition | +0.069 | 1.3% | 0.0% |
| Win streak | +0.068 | 0.9% | 0.1% |
| Wins in last 5 fights | +0.066 | 1.2% | 0.0% |
| Current champion | +0.064 | 3.2% | 0.2% |
| Last fight was a title fight | +0.062 | 2.0% | 0.2% |

## Same-day predictions of neighbouring cards (live-only adjustments)

Measured 2026-11-17 with the backtest's fold models (all model families, ensemble) on the 540 test events 2014-2026.
Each event is predicted 60 days out **together with every other card within 6 weeks of it, from the same cutoff**,
with a realistic booking proxy: another card's main event only counts as a booking if it was already public at the
cutoff (article or rankings listing), as live. Paired bootstrap (2,000 resamples over events), 95% intervals.

How often the same pairing tops several cards predicted on the same day: the top-1 pairing of 68% of events is also
the top-1 pairing of another unannounced card within 6 weeks (78% within that card's top 3); for events whose main
event was not yet public, 74% / 82%. Those shared favourites headlined the event 6.0% of the time and the other card
4.1% (not-yet-public events: 1.0% / 4.4%): they mostly reflect how little a card 60 days out reveals, not a pairing two
cards are fighting over. Pushing them apart harder than the probability calculus does (discount exponent 2-8 instead
of 1) gave a worse log loss than exponent 1 and no consistent top-k gain (top-1 -2.2 to +0.4 points).

Joint scheduling (`predict.joint_weights`): a Fight Night's probabilities are multiplied by the chance that neither
fighter headlines another unannounced card within 42 days (mean-field fixed point), numbered events are left as
scored. "Before" is the previous live rule (earlier cards only, every event type).

| Subset | Events | Top-1 before / after | Top-3 before / after | Top-5 before / after | Log loss before / after | Log-loss change (95% CI) |
|---|---|---|---|---|---|---|
| all events | 540 | 11.3% / 11.5% | 18.5% / 18.7% | 23.1% / 23.1% | 4.430 / 4.417 | -0.013 (-0.022 to -0.003) |
| numbered | 163 | 22.1% / 22.1% | 31.9% / 31.9% | 38.7% / 38.7% | 4.572 / 4.557 | -0.015 (-0.032 to +0.001) |
| Fight Night | 366 | 6.6% / 6.8% | 12.8% / 13.1% | 16.7% / 16.7% | 4.420 / 4.409 | -0.011 (-0.024 to +0.001) |
| not yet public | 359 | 1.7% / 1.7% | 3.1% / 3.1% | 4.7% / 4.7% | 4.786 / 4.770 | -0.016 (-0.026 to -0.007) |

Without any cross-event adjustment the same events score 11.5% / 18.7% / 23.3% / 4.443. With the backtest's own
(hindsight) booking proxy instead of the realistic one, top-1 is 12.8%: the proxy's knowledge of other cards' main
events is worth about 1.3 points of top-1 at 60 days.

Unknown venue (`predict.venue_scenarios`): 173 Fight Nights 2021-2026, 60 days out. Scored with the location removed
(as live for a card whose venue is not announced) the log loss is 4.035 (top-1 15.0%); averaging a UFC Apex scoring
and a US arena scoring gives 3.839 (16.2%), change -0.196 (-0.405 to -0.026); with the real location, 3.935 (16.2%).

These are historical, out-of-sample estimates of a statistical model, not guarantees about future bookings.
