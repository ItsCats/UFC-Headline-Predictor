# Accuracy review (November 2026)

This is an independent, evidence-based review of every model on the site: headliner, fight winner, method, round,
Future Champions and live tracking. It was done on copies of the data with experiment scripts; nothing in production
was changed.

Every number is labelled:
- **MEASURED**: an experiment was run to get it.
- **ESTIMATE**: a judgement, with the reasoning given.

Two findings were re-checked independently:
- **The reach leak.** A fighter with no reach on record beat an opponent with one 4.7% / 6.9% / 2.8% of the time in
  2005–09 / 2010–14 / 2015–19, against 54.9% in 2020–26.
- **The co-main title rule** at `fight_picks.py` (`title` requires `is_main_event`).

The three biggest findings:
1. **Headliner model**: it ignores booking data already in the database that lifts 60-day top-1 from 9.0% to 28.3% in
   a test.
2. **Fight picks**: the backtest is inflated by a missing-data leak; the honest winner accuracy is about 62.1%, not
   62.7%.
3. **Round model**: it is worse than always guessing the most common round.

Sandbox limits during the review:
- **Blocked hosts**: kaggle.com and ufcalendar.com did not resolve, so claims about them come from search snippets.
- **Wikipedia**: its API rate-limited this IP, so Fight Night article history could not be sampled.
- **ESPN**: the API was reachable and was verified live.
- **The Odds API**: the site answered, but no API calls were made (no key).

---

## 1. Top 10 by gain per unit of effort

| # | Recommendation | Model | Tier | Expected gain |
|---|---|---|---|---|
| 1 | Use the rankings "next fight" event and opponent columns as pair features, and inject listed pairs into the candidate set | Headliner | 0 | MEASURED: 60-day top-1 9.0% → 28.3%, top-5 19.3% → 42.8% (166 events 2023–26, conditional logit) |
| 2 | Remove the reach/height/stance missingness leak, then backfill those fields from ESPN | Fight picks | 0 + 1 | MEASURED: 2026 winner log loss 0.7025 → 0.6326; honest accuracy 62.06% |
| 3 | Regularise the outcome model, add the unused stat columns, blend with a logistic regression | Fight picks (method, exact) | 0 | MEASURED: outcome log loss 1.6145 → 1.5944, exact 32.5% → 33.9%, method given winner 52.8% → 53.9% |
| 4 | Replace the round model with a historical prior | Round | 0 | MEASURED: 47.6% → 49.3%, log loss 1.099 → 1.064 |
| 5 | Betting odds: one month of The Odds API 20K plan, then free tier | Winner | 2 ($30 once) | ESTIMATE: +3 to +5 points winner accuracy on bouts with a line |
| 6 | Full pre-UFC careers from ESPN's fight log | Winner (debutants, short UFC records) | 1 | ESTIMATE: +2 to +4 points on debut bouts, +0.5 to +1.0 overall |
| 7 | Discrete-time hazard model; fight-pick model for booked title fights | Future Champions | 0 | MEASURED: AUC up at every horizon (10-year 0.703 → 0.733; Brier 0.0871 → 0.0666) |
| 8 | Short-notice replacement feature | Winner | 0 | MEASURED: replacements win 33.6% but the model gives them 43.9% (n=274) |
| 9 | Fight Night article history and real bout-announcement dates from Wikipedia revisions; finish the pageview backfill | Headliner | 1 | ESTIMATE: +3 to +6 points Fight Night top-5 beyond #1 |
| 10 | Evaluation fixes: paired bootstrap, "unannounced only" headline metric, 120/150-day horizons, co-main title bug, persist the database | All | 0 | Prevents wrong decisions; no direct accuracy number |

---

## 2. Key diagnostic findings

### Fight picks

The published backtest was reproduced exactly (5,819 bouts): winner 62.74%, winner log loss 0.6466, outcome log loss
1.6130, exact 32.57%, method given winner 52.72%, round 47.73%. All figures in this subsection are MEASURED.

**Bug 1: missing physical data leaks the result.**
- UFCStats fills in reach only for fighters who stay around. A fighter with missing reach facing one with reach won
  4.7% (n=233, 2005–09), 6.9% (n=260, 2010–14) and 2.8% (n=143, 2015–19).
- The model learned "missing reach means loses". On the 158 pre-2026 test bouts with a missing value it was 93.0%
  right at 87% confidence.
- The mirror is now stale for new fighters: 79 of 133 fighters who debuted in 2026 lack reach, 78 height, 67 stance.
  On the 100 such 2026 bouts the model was 45.0% right at 80% confidence (log loss 1.077; Elo 0.709).
- With neutral imputation, the published numbers change like this:

| | Published | Leak removed |
|---|---|---|
| Winner accuracy | 62.74% | 62.06% |
| Winner log loss | 0.6466 | 0.6514 |
| 2015 accuracy | 66.9% | 58.7% |
| 2016 accuracy | 67.1% | 62.5% |
| 2026 winner log loss | 0.7025 | 0.6326 |
| Debut-fight accuracy | 63.4% | 61.3% |

- Live impact is smaller, because the production model also trains on 2026. Still, 15 of the 59 currently logged bouts
  have exactly one fighter with missing reach.

**Bug 2: the round model has negative skill.** Given the true method it scores 47.6% (log loss 1.099). A constant prior
by method and scheduled rounds scores 49.3% (1.064). It picks round 1 for 83% of finishes.

**Bug 3: co-main title fights are scored as 3-round non-title bouts.** In `predict_card`, `title` requires
`is_main_event`. Harrison vs Nunes at UFC 334 is logged as 3 rounds, title False. Since 2015, 79 of 228 title fights
were not the main event.

**Method skill is thin and overconfident.**
- Method accuracy is 52.1% against 49.3% for "always decision"; method log loss 0.982 against a prior of 1.025.
- When the model says KO 60–70% it happens 55.3% (n=206); submission 40–50% happens 32.4% (n=108); decision above 70%
  happens 68.3% (n=517).
- The rolling prior outcome log loss is 1.718. The 1.6195 quoted as a "prior baseline" is the v1 model's score.
- Update (v7, 2026-11-18, MEASURED, 5,831 bouts 2015-2026): method given the winner is now 54.1% for stats only and
  54.7% with betting odds (always decision: 49.3%); method log loss 0.9416 / 0.9358. The gain comes from pooling the
  with-betting-odds method split with ESPN's total-rounds and method-of-victory odds (outcome log loss −0.0059,
  −0.0088 to −0.0027). Round-by-round pace, cage size and home × crowd did not help (`docs/METHODOLOGY.md` section
  11, "Method and round inputs").

**Winner confidence is too high at the top.** Above 80% confidence the model averaged 86.3% and was right 77.8%
(n=374). After the leak fix and regularisation, calibration is fine and temperature scaling adds nothing (fitted T
1.00–1.11).

**The experiments table is inside the noise.** Changing only the random seed moves accuracy by −0.07 points with a 95%
interval of about ±0.55 points. Decisions made on +0.1 to +0.4 points cannot be told from chance.

**Where it fails most (published model):**
- Both fighters debuting: 57.7% (n=182).
- Main events: 58.7%.
- Light heavyweight: 58.4%.
- Women's flyweight: 58.3%.
- 5-round fights: 60.0%.
- Elo alone: 56.0%. "Always pick the first-listed fighter" (red corner): 57.0%.

**Short-notice replacements are overrated.** The stored `withdrawals` table identifies 354 replacement bouts.
Replacements stepping in within 30 days won 33.6% (n=274) and within 7 days 25.4% (n=63); the model gave them about
44%.

**Pre-UFC records help but barely exist.** On leak-free data the group lifts debut accuracy from 60.07% to 62.22%. Only
181 of about 1,470 debutants since 2014 have a record (49 of 648 for 2021–26), and many were never looked up (2023: 42
of 127).
- Update (v8, 2026-11-19, MEASURED, 5,831 bouts 2015-2026): FightMatrix's pre-fight rating and division rank, which
  count every professional fight, cover 93.6% of debutants (and 96.9% of all fighters). Read for every fighter they
  lift the stats-only winner accuracy from 62.44% to 63.90% (+1.46 points, +0.46 to +2.45; outcome log loss −0.0126,
  −0.0169 to −0.0086, lower in all 12 test years) and the with-betting-odds variant from 64.84% to 65.34% (outcome log
  loss −0.0066, −0.0100 to −0.0034). On the 1,163 bouts with a debutant: stats only 61.4% → 65.7% (+4.30 points, +1.98
  to +6.71). Adopted as KnockoutCast 4.5. Tested in the same run and not adopted: fighting-style profiles and
  style-vs-style match-ups (−0.0008, −0.0027 to +0.0013), judges' round-by-round scorecards (nlbair/ufc-data; winner
  −0.51 points, −0.94 to −0.07, in the trees; −0.0004, −0.0015 to +0.0006, as a decision shift), an age curve by
  division with wear and activity (−0.0008, −0.0024 to +0.0008), and the opening-to-closing line move as a tree input
  (+0.0024, −0.0000 to +0.0048, 2024-2026) or a round signal (round log loss +0.0085, +0.0025 to +0.0143)
  (`docs/METHODOLOGY.md` section 11, "Style, judges' cards, FightMatrix, age curve and line movement").
- Update (batch 3, 2026-11-19, MEASURED against v8, same 5,831 bouts): **nothing adopted**; the model stays
  KnockoutCast 4.5. Travel distance and time zones from each fighter's Wikipedia "fighting out of" before the bout
  (outcome log loss −0.0006, −0.0020 to +0.0008, 5/12 years; with unknown bases filled by random known values
  +0.0002, −0.0011 to +0.0013); the camp's record from the Wikipedia infobox "team" before the bout (−0.0001, −0.0017
  to +0.0015); the referee's finish and KO tendencies, used only as a fight-night input (shift +0.0002, −0.0001 to
  +0.0005; tree model −0.0002, −0.0013 to +0.0010; round model +0.0008, −0.0001 to +0.0016); the Nevada commission's
  official weigh-in margin (530 bouts 2024-2026; shift +0.0001, −0.0005 to +0.0006). Two did not get that far: ESPN
  recorded grappling position advances only until February 2021, and ESPN / Sherdog gyms are current only (no
  point-in-time history; a current gym leaks later success). A leak was found on the way: a Wikipedia-derived value
  exists only if the fighter's article survived until today, and articles of fighters who flopped get deleted, so
  "known" carried the future (raw travel: winner log loss −0.0014, −0.0028 to −0.0001). Unknown values are now filled
  neutrally, as the v3 rule does for physical data (`docs/METHODOLOGY.md` section 11, "Travel, grappling positions,
  officials, Nevada weigh-ins and camp").
- Update (leak audit, 2026-11-19, MEASURED on a copy of the production database): the pre-UFC record and the home
  inputs were checked for the same survivorship leak. In production 97.4% of the fighter-bouts the record is used
  for have one (ESPN logs; 99.2% in 2015-2026), and the "record known" flag alone is worth nothing (outcome log loss
  +0.0004, −0.0007 to +0.0014, against no record), while a random known record for the unknown ones keeps the whole
  gain (−0.0003, −0.0013 to +0.0008). The home inputs: flag −0.0001 / neutral fill −0.0013, both inside noise. No
  leak; KnockoutCast 4.5 and its published accuracy are unchanged (`docs/METHODOLOGY.md` §6d).

**Unused columns already in the database:** control time, strike targets (head/body/leg), strike positions
(distance/clinch/ground), knockdowns absorbed, reversals, per-round stats, referee, scorecard details.

### Headliner

All figures here are MEASURED from the feature store, the backtest JSON and conditional-logit test runs.

- **The biggest unused signal is already stored.** `ranking_entries` holds each ranked fighter's next event and next
  opponent since 2021 (about 1,700–2,100 entries a year). The model uses only a yes/no "next fight listed", which is
  true for 43% of real headliner pairs at 60 days and mixes "booked here" with "booked elsewhere".
- **How often the answer is already public** (251 events, 2021–26): the real pairing was listed as each other's next
  fight for 44% of Fight Nights and 49% of numbered events at 60 days (79% / 88% at 30 days, 12% / 14% at 90 days).
- **A trivial rule beats the ensemble.** "The best-ranked bout listed for that event is the main event" scores top-1
  36.3% at 60 days. The ensemble scores 8.4% on the same events.
- **Fight Nights have no rumour signal.** `has_article` is 0 for all 366 Fight Night test events; that is why Fight
  Night top-1 is 2.7%.
- **Popularity features are silently off.** Pageviews exist for 79 of 1,303 fighters (6%), so the pipeline disables
  them. The "without popularity" ablation is identical to "all features".
  - Update (2026-11-19, MEASURED on a copy of the production database): the backfill finished (pageviews for all
    1,303 articles), so the gate is now open and the English popularity columns are live in CardCast and MatchCast.
    A pageview exists only if the article exists today, and articles follow careers (10% of one-bout fighters have
    one, 98% of fighters with eleven or more bouts). Survivorship check (`docs/METHODOLOGY.md` §6d): giving fighters
    without an article a random article-holder's views keeps the whole gain (CardCast conditional logit −0.0008,
    −0.0022 to +0.0005; full quick backtest +0.0039, −0.0132 to +0.0205; MatchCast +0.0018 and −0.0022 for two
    draws), so the live models do not use the leak. The Wikidata regional ties of CardCast 6.0 pass the same test
    (the "has a Wikidata item" flag alone: +0.0015, nothing; neutral fill −0.0031). No change.
- **Candidate misses at 60 days:** 2.8% a headliner not in the pool, 8.3% in the pool but not retrieved, 11.9% both
  retrieved but the pair not generated or capped. Recall is 71.6% for Fight Nights and 91.4% for numbered events.
- **Calibration is unstable but pooling does not fix it.** The "other" probability swings from 0.08 to 0.62 by year
  against a true rate of 23%. A pooled calibrator changed log loss by +0.017 (interval −0.013 to +0.047), so no gain.
- **Ensemble weights swing year to year.** They are fitted on about 42 events (2026: conditional logit 0.51, LightGBM
  binary 0.49; 2020: 0.63 / XGBoost 0.23 / random forest 0.14).
- **Live horizons are outside training.** The three logged unannounced predictions were made 68, 75 and 110 days ahead;
  the model trains on 30/60/90.
- **Entity matching:** 129 ranking entries are unresolved. Carlos Diego Ferreira is missing in 63 snapshots (2020–23)
  and Mizuki Inoue in 29 (current). There are 10 duplicate normalised names; "Anthony Romero" is unresolved at UFC 332.
- **Docs disagree.** `docs/RESULTS.md` says top-1 6.1% and log loss 4.724; another summary says 6.5% and 4.617; the
  README says 13.5% / 35% for numbered events against 14.1% / 30.7% in RESULTS.

### Future Champions

- **Raw probabilities are badly overconfident at the top** (MEASURED, stored artifact). At 1 year, forecasts averaging
  62% came true 14% (n=14). At 10 years, forecasts averaging 77% came true 10% (n=378).
- **The Platt step is not validated out of sample.** Fitted honestly on earlier forecasts only, it under-predicts at
  long horizons: 7-year mean 1.7% against a base rate of 4.2% (MEASURED).
- **Recalibrated Elo is no better than raw Elo on title fights.** On 95 title fights (2020–26) with a known champion:
  raw Elo log loss 0.6534, rolling-recalibrated Elo 0.6576, fight-pick model 0.6263, 50/50 blend 0.6247 (MEASURED;
  small sample). Challengers won 33.7%; the pick model still gives them 42.1%.

### Live tracking and data safety

- The database, including the only prospective prediction log and `scheduled_bouts.first_seen_at`, lives only in the
  GitHub Actions cache. A cache eviction loses the track record.
- Live logging started 2026-11-09, so there are no scored predictions yet.

---

## 3. Recommendations by cost

### Tier 0: code and modelling only

**0.1 Headliner: next-fight features and candidate injection.**
- **What:** in `features/context.py` (`RankSnapshot`), keep `next_fight_opponent` as well as the event. In `builder.py`
  `pair_frame`, add `nf_this_mutual`, `nf_this_count`, `nf_other_count`, `nf_mutual_other`, `nf_this_rule_top`. In
  `candidates.generate_pairs`, always add pairs listed against each other. Map event codes ("UFC on ESPN 58") to events
  via the Wikipedia list of events; numbered codes map directly.
- **Gain (MEASURED, conditional logit, 166 events 2023–26, uniform negative sampler):**

| Horizon | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| 30 days | 12.0% → 48.8% | 20.5% → 68.7% | 24.7% → 71.7% |
| 60 days | 9.0% → 28.3% | 16.3% → 40.4% | 19.3% → 42.8% |
| 90 days | 3.6% → 6.0% | 6.6% → 10.2% | 8.4% → 12.7% |

- At 60 days, Fight Night top-1 went 5.3% → 19.3% and top-5 11.4% → 36.8%; numbered top-1 15.7% → 47.1%.
- **On events where the pairing was not yet listed**, top-5 still rose at 60 days from 10.5% to 20.2% (n=114; top-1
  unchanged at 6.1% → 5.3%). It rose at 30 days from 6.5% to 21.7% (n=46) and at 90 days from 7.5% to 9.4% (n=160).
  This is the gain from eliminating fighters booked elsewhere.
- Injection also recovers listed pairs missing from the candidate set: 3.6% of events at 60 days, 7.6% at 30.
- **Caveats:** the test's code-to-event map used where the listed fighters actually fought next, which approximates a
  public fact. Most of the 30/60-day gain is reading announcements, so report "announced" and "unannounced"
  separately. Coverage is ranked fighters, 2021 onwards.
- **Effort:** 8–12 hours.
- **Validate:** bump `FEATURE_VERSION`, run `python -m ufcpredictor backtest`, compare `by_announcement` and
  `by_event_type`; add an ablation "without next-fight features".

**0.2 Fight picks: remove the missingness leak.**
- **What:** in `fight_picks._side`, impute reach/height by weight-class median, stance as orthodox, age as median, and
  unknown `home` as 0 (as the headliner model already does). Fix the co-main title rule in `predict_card`: title
  whenever a champion is in a bout of their division; 5 rounds when title or main event.
- **Gain:** see section 2. The backtest becomes honest and 2026 log loss drops by 0.07.
- **Effort:** 2 hours.
- **Risk:** the headline accuracy drops 0.7 points.
- **Validate:** `F.backtest(D)` before and after, reporting accuracy on bouts with any missing physical value. It
  should be near 60%, not 93% or 45%.

**0.3 Fight picks: regularise, add stat features, blend.**
- **What:**
  - In `_lgbm`: `n_estimators=200, num_leaves=8, min_child_samples=120, reg_lambda=20`.
  - A new feature group from `bout_stats` and `bout_round_stats`: control time for and against per 15 minutes,
    head/body/leg and distance/clinch/ground shares, knockdowns and submission attempts absorbed, separate KO-loss and
    submission-loss rates, round-1 finish rates, KO losses in the last 3 fights.
  - Average 70/30 with a multinomial logistic regression on the same features.
- **Gain (MEASURED, paired bootstrap against the leak-free model):**

| Step | Outcome log loss change | 95% interval |
|---|---|---|
| Regularisation | −0.0095 | −0.0148 to −0.0043 |
| New features (on top) | −0.0060 | −0.0097 to −0.0023 |
| Logistic blend (on top) | −0.0049 | −0.0072 to −0.0027 |

- Full stack: winner 62.91%, winner log loss 0.6470, outcome log loss 1.5944, exact 33.9%, method given winner 53.9%.
  The leak-free baseline is 62.06% / 0.6514 / 1.6145 / 32.5% / 52.8%.
- The gain is mostly method and probability quality. Winner accuracy gains are not significant; UFC-only statistics
  top out around 62–63%.
- **Effort:** 6–8 hours.
- **Validate:** add the group to `GROUPS`, compare with a paired bootstrap on per-bout log loss (see 0.8).

**0.4 Round: use a prior.**
- **What:** replace `FightPickModel.round` with the empirical P(round | method, scheduled rounds) over the last 10
  years.
- **Gain:** MEASURED above (47.6% → 49.3%). A small regularised model reached 49.1%, so there is no learnable signal
  with the current features.
- Consider showing the round distribution or "over/under 1.5 rounds" instead of a single round.
- **Effort:** 2 hours.

**0.5 Short-notice replacement feature.**
- **What:** for history, derive (bout, replacement side, days of notice) from `withdrawals`. Live, use
  `scheduled_bouts.first_seen_at` (a bout first seen under about 21 days out).
- **Gain (MEASURED):** on 301 replacement bouts, accuracy 66.4% → 67.8% and winner log loss 0.6255 → 0.6202. Overall
  change is −0.0004 because the data only start in 2019. The model still gives replacements 42.8% against 33.9%
  actual, so add a fitted logit offset (ESTIMATE: another −0.01 log loss on those bouts).
- **Effort:** 4 hours.
- **Risk:** withdrawals cover roster-listed fighters only.

**0.6 Future Champions: hazard model and title-fight probability.**
- **What:** in `champions_forecast.py`, replace the stacked "title within k years" labels with person-year rows (did
  the fighter first win a title in year j, given none before). This uses every partially observed snapshot. Use the
  fight-pick probability, with a fitted challenger shift, in `booked_title_fights`.
- **Gain (MEASURED, same test rows, same features):**

| Horizon | AUC | Brier |
|---|---|---|
| 1 year | 0.893 → 0.907 | 0.0093 → 0.0091 |
| 3 years | 0.828 → 0.840 | 0.0251 → 0.0233 |
| 5 years | 0.794 → 0.809 | 0.0398 → 0.0346 |
| 7 years | 0.754 → 0.776 | 0.0564 → 0.0466 |
| 10 years | 0.703 → 0.733 | 0.0871 → 0.0666 |

- The top bin stays overconfident (forecasts above 35% came true 8–22%), so keep the calibration and division caps, but
  evaluate them with a nested rolling fit.
- **Effort:** 6–8 hours.
- **Validate:** `evaluate(panel)` per horizon, plus a nested calibration table.

**0.7 Headliner evaluation and training setup.**
- Add 120- and 150-day horizons to `cfg.horizons`.
- Make "not yet announced" (article or next-fight listing) the headline metric, and use it for the live Beta prior in
  `tracking.py`.
- Replace per-year ensemble weights with weights pooled over all past folds. This is untested; the expected effect is
  stability rather than accuracy.
- **Effort:** 4–6 hours plus one backtest.

**0.8 Experiment hygiene.**
- Have `fight_picks.backtest` return per-bout probabilities.
- Accept a feature group only if a paired bootstrap on log loss excludes zero.
- Average 3 seeds.
- **Effort:** 3 hours.

**0.9 Small fixes.**
- Add aliases for the unresolved ranked names: Carlos Diego Ferreira, Mizuki Inoue, Stephen Erceg, Antônio Rogério
  Nogueira, Oleksiy Oliynyk, Darya Zheleznyakova, Sergey Spivak.
- Persist `data/ufc.sqlite3` or at least the `predictions`, `pick_log` and `scheduled_bouts` tables outside the Actions
  cache (release asset or data branch).
- Regenerate the README numbers.
- **Effort:** 3 hours.

### Tier 1: free external data

**1.1 ESPN athlete endpoint for missing physical data.**
- **What:** extend `sources/espn.py`, which already calls `sports.core.api.espn.com/v2/sports/mma/athletes/{id}`, to read
  `reach`, `height`, `stance`, `dateOfBirth`.
- **Evidence (MEASURED, live calls):** 6 of 6 random 2026 debutants missing reach in the database had height, stance
  and date of birth on ESPN; 5 of 6 had reach.
- **Effort:** 3 hours.
- **Risk:** the ESPN API is undocumented with no published licence. It is the same exposure the project already has.
  Keep volume low, cache, and do not republish raw data.

**1.2 ESPN fight log for pre-UFC careers.**
- **What:** `athletes/{id}/eventlog` returns the full dated professional history including regional fights, with
  winner, method and round per competition.
- **Evidence (MEASURED):** McGregor returns 29 fights (15 UFC, 4 Cage Warriors, 10 other) from 2008-03-08. Six 2026
  debutants returned 7–13 fights each, with a record summary on the athlete.
- **Use:** build point-in-time pre-UFC features for every debutant, replacing 12% Wikipedia coverage. Add opponent
  quality from the opponent's own record. Seed a debutant's starting Elo from it.
- **Gain (ESTIMATE):** +2 to +4 points on the 1,162 debut bouts and +0.5 to +1.0 overall. Reasoning: the existing group
  gives +2.15 points on debut bouts at 12% coverage.
- **Effort:** 10–14 hours. About 25,000 requests for the backfill, so spread it over daily runs as `pre_ufc.py` already
  does.
- **Risk:** same ESPN caveat. Check that ESPN fight logs are not back-edited in ways that break point-in-time use (use
  fight dates only).
- **Validate:** the `pre_ufc` group ablation with paired bootstrap, reported on debut bouts and on bouts where the less
  experienced fighter has 3 or fewer UFC fights.

**1.3 Wikipedia revision history for all event articles.**
- **What:** extend `wiki_event_history.py` to Fight Nights (page moves keep history under the final title). Extract each
  bout's first-appearance date.
- **Gives:**
  - The rumour signal for Fight Nights, including unranked fighters.
  - Real point-in-time bookings to replace the backtest booking proxy.
  - Short-notice flags for all bouts back to about 2010.
- **Gain (ESTIMATE):** +3 to +6 points Fight Night top-5 beyond 0.1, plus a cleaner backtest.
- **Effort:** 12–16 hours.
- **Risk:** Wikimedia rate limits. Their 2026 rules give higher limits to authenticated clients; a free account token
  is the compliant route. This could not be tested from the sandbox.

**1.4 Finish the pageview backfill.** Same fix (authenticated client, or run once from a home network). It restores a
whole documented feature group. Gain unknown until measured (the ablation is currently a no-op). Effort: 2 hours.

**1.5 Historical rankings 2013–2017 (Kaggle `martj42/ufc-rankings`).** This would give real ranks for 2013–2017,
before Wikipedia snapshots begin in September 2017. ESTIMATE: small, since it helps old training years only. Licence
unverified; Kaggle was unreachable. Low priority.

**1.6 Red-corner flag from ESPN `order`.**
- **Evidence (MEASURED):** ESPN order 1 equals UFCStats fighter 1 in 100% of bouts since 2020, but only 71–87% in
  2010–14.
- Used for all years it hurts (winner log loss +0.0037). Used only from 2019 it helps slightly (−0.0014, interval
  −0.0022 to −0.0006).
- Before using it, log ESPN's pre-fight order daily and confirm it does not change after the fight.
- It largely duplicates odds. Low priority.

### Tier 2: low cost

**2.1 Betting odds (The Odds API, $30 once, then free tier).** The existing plan is sound. Critique:
- **Size of the prize:** closing favourites are reported to win 68.6% of 6,210 UFC fights since 2012 (opening 66.2%),
  and 66.3% in a Pinnacle sample of 558. That is 4–6 points above the model's 62%. ESTIMATE: +3 to +5 points on bouts
  with a line.
- **Expect the market to carry almost all of it.** The plan's own rule (adopt only if model plus odds beats both) will
  probably show the model adds little for the winner. Its value then is method, round and bouts with no line yet.
- **Use the credits better.** The historical endpoint costs 10 credits per region per market. If one request returns
  every listed MMA event at that timestamp (the plan's arithmetic implies one request per event), four snapshots per
  event week (7 days, 2 days, 1 day, 3 hours) come to about 13,000 credits, inside 20K. Check both points in the API
  docs before paying.
- **Limits:**
  - Data start June 2020 (about 3,200 bouts), so use a two-parameter stacker rather than a tree feature.
  - No historical method props.
  - First picks, made weeks out, will usually have no line.
- **Also feed it to Future Champions** for booked title fights.
- **Terms:** per the search summary of their terms page, the restriction is on reselling data as a feed, and
  attribution is optional. The page was not read directly; confirm before showing "market favourite".
- **Free pre-2020 extension:** Kaggle `mdabbert` (2010–2020), reported as CC BY 4.0 on a mirror; odds provenance is
  unclear. Backtest only, if at all.
- **Effort:** 8–12 hours.

### Tier 3: over $20 a month

- **3.1 Ongoing Odds API paid plan ($30–59 a month) for method props.** Not recommended: no history to validate against.
- **3.2 Sportradar or other licensed MMA feeds.** Not recommended: nothing found that the free sources lack for these
  models.

---

## 4. Not worth doing

- **Elo parameter tuning.** MEASURED: best parameters on 2005–14 give test log loss 0.6813 against 0.6818 now.
- **Time-decay sample weights (8-year half-life).** MEASURED: outcome log loss +0.0037.
- **Temperature scaling of fight picks** after the leak fix and regularisation. MEASURED: no gain.
- **Pooled or per-event-type headliner calibrators.** MEASURED: +0.017 log loss, not significant.
- **More hyperparameter search.** MEASURED: four regularised variants all land at 1.604–1.611.
- **Red-corner feature across all years.** MEASURED: hurts.
- **A learned round model with current features.** MEASURED: no skill. (2026-11-17: a hazard model built on the
  prior does help a little: round log loss -0.0066, 95% interval -0.0101 to -0.0031, accuracy unchanged; adopted,
  see METHODOLOGY.md section 11.)
- **Already rejected, no new angle:** opponent-adjusted rates, Glicko, venue, wider candidate rules, roster-off
  features, numbered specialists.
- **Scraping BestFightOdds, Tapology or UFCStats directly.** Terms are unverified or forbid it; the API covers the need.
- **News or sentiment sources.** Rejected by the project owner.
- **Deep models or larger ensembles.** At 8,380 bouts, model capacity is not the constraint; data is.
- **Batch 3 (2026-11-19), MEASURED:** travel / time zones and camp from Wikipedia (no gain once the survivorship
  flag is removed), the referee as a fight-night input (no stable effect; judges cannot be used without leaking the
  outcome), the Nevada weigh-in margin (too few bouts to show anything; the PDFs arrive after the card), ESPN position
  advances (recorded only until February 2021) and current gyms (no point-in-time history).

---

## 5. Suggested order of work

1. **Day 1 — correctness.** 0.2 (leak and co-main title bug), 0.4 (round prior), 0.8 (bootstrap), 0.9 (aliases,
   persist the database), 1.1 (ESPN physicals). Re-run the picks backtest and publish honest numbers.
2. **Days 2–3 — headliner.** 0.1 (next-fight features and injection) and 0.7 (horizons, unannounced headline metric).
   Full backtest.
3. **Day 4 — fight picks.** 0.3 (regularise, stat features, blend) and 0.5 (replacement feature).
4. **Day 5 — Future Champions.** 0.6.
5. **Week 2 — free data.** 1.2 (ESPN careers, spread over daily runs), then 1.3 and 1.4 once Wikimedia authenticated
   access is set up.
6. **Then — odds.** 2.1, after the leak fix so the "model vs market vs both" comparison is fair.

---

## Sources

- The Odds API MMA page and docs (historical from June 2020, credit costs): https://the-odds-api.com/sports/mma-ufc-odds.html , https://the-odds-api.com/liveapi/guides/v4/ , https://the-odds-api.com/historical-odds-data/ , https://the-odds-api.com/terms-and-conditions.html
- Favourite win rates: https://www.ufcalendar.com/blog/ufc-odds-line-movement-14-year-study (search snippet only), https://agentmma.com/mma-lab/ufc-favorites-win-rate
- Red-corner effect: https://www.stat.cmu.edu/capstoneresearch/fall2024/315files_f24/team11.html , https://agentmma.com/mma-lab/ufc-red-corner-advantage
- Wikimedia API access and rate limits: https://www.mediawiki.org/wiki/Wikimedia_APIs/Access_policy , https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html
- Kaggle datasets (via mirrors): https://baselight.app/u/kaggle/dataset/martj42_ufc_rankings , https://k8sapi.openml.org/d/43464
- FightMatrix (pre-fight ratings and ranks; robots.txt and Terms and Conditions checked 2026-11-19): https://www.fightmatrix.com/robots.txt , https://www.fightmatrix.com/terms-conditions/ , https://www.fightmatrix.com/past-events-search/?org=UFC
- Nevada Athletic Commission results PDFs (weigh-in weights, referees; robots.txt checked 2026-11-19): https://www.boxing.nv.gov/robots.txt , https://www.boxing.nv.gov/results/
- GeoNames (offline coordinates and time zones, CC BY 4.0, via the geonamescache package): https://www.geonames.org , https://pypi.org/project/geonamescache/
- ESPN per-fight competitor statistics (position advances; checked 2026-11-19): https://sports.core.api.espn.com/v2/sports/mma/leagues/ufc/events/600049124/competitions/401706833/competitors/2335639/statistics
- Judges' round-by-round scorecards: Noah Bair, "UFC Data: scorecards, round statistics, and betting odds, 2013 to 2026", version 0.1.1, doi:10.5281/zenodo.23458636, CC BY 4.0, https://github.com/nlbair/ufc-data (round scores from MMA Decisions, https://mmadecisions.com ; fights from UFCStats)
- Margin removal (Shin and alternatives): https://search.r-project.org/CRAN/packages/implied/vignettes/introduction.html , https://link.springer.com/article/10.1007/s10479-022-04722-3
