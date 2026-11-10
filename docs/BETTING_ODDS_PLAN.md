# Plan: betting odds as a fight-pick input (proposal, not implemented)

Status: **proposal for review.** Nothing in this plan has been built, and nothing will be until you approve it.
The Odds API prices below were **confirmed from a screenshot of the official pricing page (November 2026)**.
The credit cost of historical requests (10 per market and region) comes from third-party pages; check it in the
API documentation before paying.

### The Odds API plans (official pricing page)

| Plan | Price | Credits / month | Historical odds |
|---|---|---|---|
| Starter | Free | 500 | **No** ("most bookmakers") |
| 20K | $30 / month | 20,000 | Yes |
| 100K | $59 / month | 100,000 | Yes |
| 5M | $119 / month | 5,000,000 | Yes |
| 15M | (larger tier) | 15,000,000 | Yes |

**Recommendation: one month of the 20K plan ($30), then drop to the free Starter plan.** The backfill needs
historical odds (only available on paid plans) and about 5,000 credits. The daily live updates need about 30
credits a month, which the free plan covers. Nothing needs the 100K or bigger plans.

## 1. Why odds

* Betting markets combine everything that is public: injuries, camp news, weight-cut rumours, style matchups,
  and money from people who study the sport full time. In most sports the **closing line** is the
  hardest single number to beat for "who wins".
* Our fight-pick model currently picks the winner **62.4%** of the time in the rolling backtest (2015 onward).
  Market favourites in the UFC are commonly reported to win roughly two-thirds of the time. That is a
  claim we would measure ourselves before relying on it (see step 4).
* Odds help the **fight picks** (winner, and indirectly the method). They do **not** help the headliner model:
  odds only exist once a fight is booked, and the headliner model's whole job is to predict before then.

**Honest expectation:** winner accuracy improves by about **+2 to +5 points**, and the probabilities become
noticeably better calibrated. The method (KO / submission / decision) and round picks would improve much less,
because historical method-of-victory odds are rarely available. This is an estimate; the backtest in step 4
decides.

## 2. Where the odds would come from

| Option | What you get | Cost | Verdict |
|---|---|---|---|
| **The Odds API** (the-odds-api.com) | Live moneyline odds from many bookmakers (MMA is supported). Historical snapshots of MMA odds go back to about **mid-2020**. | Free: 500 credits a month, no historical odds. **$30 a month for 20K credits** or **$59 a month for 100K**, both with historical odds. A historical request costs **10 credits** per market and region (reported). | **Recommended.** Official API with documented terms. |
| Kaggle UFC datasets (e.g. "UFC Fights 2010–2020 with Betting Odds", "Ultimate UFC Dataset") | One odds figure per fighter per fight, 2010 to about 2023. | Free | Only after checking each dataset's licence, and whether its odds are opening or closing lines. The odds were originally collected from odds sites, so where they came from is murky. Useful at most for extending the backtest before 2020. |
| Other odds APIs (OddsPapi, SportsGameOdds, SharpAPI, …) | Similar live coverage; some have larger free tiers. | Varies | Alternatives if The Odds API's terms don't fit. |
| Scraping BestFightOdds or a sportsbook | Full line history | "Free" | **Not recommended.** Automated scraping of these sites is likely to conflict with their terms of use, and the project's rule is to respect robots.txt and terms of service. I could not check their robots.txt from here. |

### Rough cost with The Odds API
* **One-time historical backfill** (mid-2020 to now): about 260 events × 2 snapshots (a week before, and just
  before the event) × 1 market (moneyline) × 1 region (US) × 10 credits ≈ **5,200 credits**. That fits in one
  month of the $30 plan, which can then be cancelled.
* **Daily live updates:** one request per day for the MMA moneyline in one region ≈ 1 credit × 30 days =
  **about 30 credits a month**. That is inside the **free tier**.
* So the likely total is **about $30 once, then $0 a month**, provided the free tier's terms allow this use. If
  you later want odds from several regions or prop markets (method of victory), budget **$30–59 a month**.

## 3. How it would plug in (design)

1. **New source module** `ufcpredictor/sources/odds.py`:
   * Calls the API with the key kept in a GitHub Actions secret (like the Netlify token). The key never goes in
     the repository.
   * Stores snapshots in a new `odds_snapshots` table (event, two fighters, bookmaker, price, snapshot time).
   * Matches fighter names to our fighter ids with the same name-matching rules the roster uses.
2. **Removing the bookmaker margin ("de-vigging"):** convert each pair of prices into probabilities that add up
   to 100%. The first version spreads the margin proportionally; a method that handles longshots better (Shin's)
   is optional. Then take the **median across bookmakers**.
3. **Point-in-time use:**
   * The backtest only uses the snapshot taken *before* the moment the pick would have been made. Two variants
     would be tested: odds a week out, and closing odds.
   * Live picks use the latest snapshot.
   * A bout with no odds yet (cards are often announced before lines open) falls back to the current model.
4. **Two ways to combine:**
   * **(a) Feature:** `market_p` and `market_logit` become a new switchable feature group (`odds`) in the fight-pick
     model, like `home` or `glicko` today. The model learns how much to trust the market against its own
     statistics.
   * **(b) Blend:** a small logistic "stacker" combines the model's log-odds with the market's, fitted on earlier
     years only.
   * Both are backtested and only the better one is adopted.
5. **Website:**
   * By default we would **not republish raw odds** (redistribution may be restricted by the provider's terms).
   * We would show only "Market favourite: X" and whether our pick agrees with the market.

## 4. How we decide whether it's worth it

* Run the same rolling backtest as the other feature groups, on **2021 onward** (where odds exist), comparing:
  1. our model alone,
  2. the market alone (pick the favourite),
  3. model + odds.
* **Adopt only if** model + odds beats *both* the model alone *and* the market alone on winner log loss. If the
  market alone is as good, the honest conclusion is that our statistics add nothing for the winner. In that case
  we keep the model's value in the method and round picks, and say so on the site.
* Results go into RESULTS.md like every other experiment.

## 5. Risks and responsibilities

* **Gambling:**
  * Adding odds makes the site look more like a betting tool.
  * The existing "just predictions, not accurate enough to bet on" disclaimer stays, plus a short
    responsible-gambling note with a helpline link.
  * **No affiliate or sportsbook links** unless you decide otherwise later. Those bring age-gating and
    advertising rules that vary by state and country.
* **Terms of service:**
  * Read the provider's terms for public display and caching before going live.
  * Attribution is shown if required.
* **Dependence:** if the API stops working or the key runs out, the model falls back to the current
  statistics-only picks automatically, and the daily pipeline never fails because of odds.
* **Leakage:** a closing line taken *after* a late opponent change belongs to the new bout. Matching is done by
  the pair of fighters, as in the live record.

## 6. Work estimate

About **1–1.5 days** of build time:
* source module and tests,
* backfill run,
* two backtest variants,
* site badge and disclaimer text,
* README/METHODOLOGY and NOTICE (data attribution) updates.

## 7. Decisions needed from you

1. Use **The Odds API**: the 20K plan for one month ($30) for the backfill, then the free Starter plan? Or try
   free sources only first?
2. Is it OK to show **"market favourite"** on the site, or keep odds as a hidden model input only?
3. Should we try **method-of-victory prop odds** later? They need a paid plan every month, and historical
   coverage is thin.

### Sources consulted
* The Odds API, MMA/UFC page and pricing as summarised by search: https://the-odds-api.com/sports/mma-ufc-odds.html ,
  https://the-odds-api.com/
* Third-party reviews and comparisons: https://sportsapis.dev/apis/the-odds-api ,
  https://oddspapi.io/blog/the-odds-api-free-tier-limits
* Kaggle-derived datasets: https://baselight.app/u/kaggle/dataset/mdabbert_ufc_fights_2010_2020_with_betting_odds ,
  https://baselight.app/u/kaggle/dataset/mdabbert_ultimate_ufc_dataset
