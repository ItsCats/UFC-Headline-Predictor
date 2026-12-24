# Internal interface contracts

This file pins the interfaces between components so they can be built in parallel.
Python ≥ 3.10, must run on **Windows 11** and Linux (use `pathlib`, `encoding="utf-8"` on
every file open, no `fork`-only multiprocessing, no shell-outs). Code must work with
**pandas 2.2+ and pandas 3.x** (no chained assignment, no reliance on object dtype for strings,
use `.loc`, avoid `inplace=True`), numpy 1.26+/2.x.

Already implemented (read them, do not rewrite them):

| Module | What it gives you |
|---|---|
| `ufcpredictor/config.py` | `get_settings()` (paths, debug, user agent), `configure(...)`, `ModelConfig` |
| `ufcpredictor/errors.py` | `UFCPError` hierarchy: `NetworkError`, `SourceUnavailableError`, `BlockedError`, `ParseError`, `DataValidationError`, `InsufficientDataError`, `ModelError`, `NotTrainedError`, `EventResolutionError`, `describe_exception()` |
| `ufcpredictor/logging_setup.py` | `get_logger(name)` |
| `ufcpredictor/db.py` | SQLite schema (read `SCHEMA`), `connect()`, `session()` (transaction), `reader()`, `query()`, `read_df()`, `upsert_many()`, `record_issue()`, `utcnow_iso()` |
| `ufcpredictor/http.py` | `HttpClient(source, min_interval=..)` with `.get(url, params=, cache_ttl=, ...)` → `FetchResult(.content, .text, .json(), .status, .from_cache, .stale, .fetched_at)`, `.get_json()`, `FOREVER`, `looks_like_challenge()`, `probe()`. Handles retries, Retry-After, robots.txt, anti-bot challenge detection (raises `BlockedError`, never bypass), caching, fetch logging. **All network access must go through HttpClient.** |
| `ufcpredictor/sources/base.py` | `SourceInfo`, `HealthResult`, `record_status()`, `ensure_registered()`, status constants |
| `ufcpredictor/ingest/normalize.py` | `normalize_name`, `canonical_division`, `DIVISIONS`, `canonical_country`, `parse_location`, `event_type`, `event_number`, `parse_date`, `canonical_method`, `parse_title_bout`, `headliners_from_event_name`, `strip_headliners`, ... |
| `ufcpredictor/features/elo.py` | `compute_elo(bouts_df)`, `elo_as_of(rows, cutoff)`, `EloParams` |

Real responses captured from the live sources on 2026-11-09 are in `tests/fixtures/` — build
parsers against them and use them in tests. Tests must not need the network (live tests, if any,
must be marked `@pytest.mark.network` and skipped unless env `UFCP_NETWORK_TESTS=1`).

General rules for every source module
* Never fabricate or default missing values: unknown → `None`.
* Validate parsed output; if it looks wrong (e.g. zero rows, impossible dates) raise `ParseError`
  with a message saying what was expected and what was found.
* Parsers are pure functions (`parse_*`) that take text/JSON and return records; fetch functions wrap
  them. This keeps parsers testable offline.
* Each module exposes `INFO: SourceInfo` and `health_check(...) -> HealthResult`.
* `health_check` must never raise: catch everything, return status `ok|degraded|stale|blocked|down`.

---------------------------------------------------------------------------------------------------

## 1. Record shapes returned by sources

```python
EventRecord = {
  "name": str,                 # display name, e.g. "UFC 336: Van vs. Kape" or "UFC Fight Night 297"
  "wiki_title": str | None,    # Wikipedia article title if known
  "espn_id": str | None,
  "date": "YYYY-MM-DD" | None, # local event date
  "venue": str | None,
  "location_raw": str | None,
  "city": str | None, "region": str | None,
  "country": str | None,       # canonical_country()
  "status": "scheduled" | "completed" | "cancelled",
  "source": str,               # 'wikipedia' | 'espn' | 'ufcstats'
}

CardBout = {
  "bout_order": int,           # 0 = main event, 1 = co-main, ...
  "is_main_event": bool,
  "weight_class": str | None,  # canonical_division()
  "scheduled_rounds": int | None,
  "fighter1_name": str, "fighter2_name": str,
  "fighter1_ref": dict, "fighter2_ref": dict,   # source-specific ids, e.g. {"espn_id": "...", "nationality": "Brazil"} or {"wiki_title": "..."}
  "winner_name": str | None,   # completed bouts only
  "is_tba": bool,              # True when either side is "TBA"/"Opponent TBA" (then names may be placeholders and must not be resolved)
}

RankingEntry = {
  "division": str,             # canonical division, or "P4P" / "Women's P4P"
  "rank": int,                 # 0 = champion (or interim champion), 1..15 contenders
  "is_champion": bool, "is_interim": bool,
  "fighter_name": str,         # display name
  "wiki_title": str | None,    # link target (Wikipedia only)
  "nationality": str | None,   # canonical country
  "record_text": str | None,
  "next_fight_event": str | None, "next_fight_opponent": str | None,
  "note": str | None,          # e.g. injury / vacated text from the "next fight" column
}

RankingsSnapshot = {
  "source": "wikipedia" | "ufc.com" | "octagon",
  "published_at": "ISO-8601 UTC",   # Wikipedia: revision timestamp; others: fetch time
  "revision_id": str,              # wiki revid; for others a hash of the content
  "as_of_label": str | None,       # e.g. "Rankings released on October 31, 2026"
  "system": "meta" | "media" | None,
  "entries": list[RankingEntry],
}
```

## 2. `ufcpredictor/sources/wikipedia.py` (+ pure parsers in `wiki_parsers.py`)

Endpoint: `https://en.wikipedia.org/w/api.php` (use `formatversion=2`, `format=json`, `maxlag=5`).
Wikimedia rate-limits shared IPs aggressively (HTTP 429 with Retry-After) – use one `HttpClient("wikipedia", min_interval=1.0)` and let it back off. Revisions fetched by revid are immutable → `cache_ttl=FOREVER`.

```python
INFO: SourceInfo
class WikipediaClient:
    def __init__(self, http: HttpClient | None = None, pageviews_http: HttpClient | None = None): ...
    def current_wikitext(self, title: str) -> dict      # {"title","revid","timestamp","wikitext"}; cache_ttl ~ 3h
    def revision_as_of(self, title: str, as_of_iso: str) -> dict | None   # latest revision with timestamp <= as_of
    def resolve_titles(self, names: list[str]) -> dict[str, dict | None]
        # batch (≤50 per request) query with redirects=1 + prop=description|pageprops;
        # value {"title": resolved_title, "description": str|None, "is_mma": bool} or None if missing/disambiguation.
        # is_mma = description mentions "mixed martial art"/"MMA"/"fighter"/"UFC".
    def pageviews_monthly(self, title: str, start_month: "YYYY-MM", end_month: "YYYY-MM") -> list[dict] | None
        # wikimedia REST per-article monthly user views; [{"month":"YYYY-MM","views":int}], None on 404 (no data)
        # host wikimedia.org (separate HttpClient, min_interval ~0.1s). Data exists from 2015-07.

def parse_rankings_wikitext(wikitext: str) -> list[RankingEntry]
    # Must handle all historical layouts (fixtures: rankings_2018, _2020, _2023, _2026-11):
    #  - sections "=== Heavyweight ===" (under "== Weight class rankings ==") or "== Heavyweight ==";
    #  - 2026: "==Men's Meta rankings==" AND "== Men's media rankings ==" (same divisions twice) ->
    #    return entries for BOTH with an extra key "system": "meta"|"media" (Meta = official from 2026-06-20).
    #  - champion row marked "C" (e.g. "! style=\"background:gold\"|{{Tooltip|C|Champion}}" or "| align=\"center\" |C");
    #    interim "IC"; contenders 1..15 (ties possible: keep both).
    #  - fighter = first [[wikilink]] in the row after the rank cell; nationality from {{flagicon|XXX}} / {{flag|..}}.
    #  - 2023+ "Next fight" columns -> next_fight_event / next_fight_opponent / note (e.g. "(March 7, 2026) – Eye surgery").
def parse_rankings_label(wikitext: str) -> str | None
def validate_rankings(entries) -> list[str]      # [] = plausible (>=8 divisions, most with >=10 rows, <=2 champions per division)
def parse_events_list(wikitext: str) -> dict     # {"scheduled": [EventRecord], "past": [EventRecord]}  (handle rowspan!)
def parse_event_card(wikitext: str) -> list[CardBout]
    # Event article (e.g. "UFC 334"): fight card tables / {{MMAevent bout}} templates; main card first bout = main event.
    # Fetch a couple of real event pages yourself (scheduled and past) to build fixtures.

def fetch_current_rankings(client=None) -> RankingsSnapshot          # page "UFC rankings"
def fetch_rankings_history(dates: list[str], client=None, progress=None) -> list[RankingsSnapshot]
    # dates = ISO dates; for each, the latest revision <= date (deduplicate by revid). Skip (log + record_issue)
    # revisions that fail validation instead of storing garbage. progress(i, n) callback optional.
def fetch_scheduled_events(client=None) -> list[EventRecord]          # page "List of UFC events"
def fetch_event_card(title: str, client=None) -> list[CardBout]
def health_check(client=None) -> HealthResult
```

## 3. `ufcpredictor/sources/espn.py`

Endpoints (JSON, no key): `https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard?dates=YYYY`
(→ `leagues[0].calendar`: `{label, startDate, event.$ref}` – event id is in `$ref`) and
`...scoreboard?dates=YYYYMMDD` or a range `YYYYMMDD-YYYYMMDD` (→ `events[]` with `competitions[]`).
In `competitions`, **the last competition is the main event** (verify against fixtures, e.g. UFC 200 → Tate vs Nunes).
Competitor: `athlete.displayName`, `athlete.flag.alt` (nationality), `id` (athlete id), `winner`. "TBA"/"Opponent TBA" placeholders exist.
Athlete: `https://sports.core.api.espn.com/v2/sports/mma/athletes/{id}` (`citizenship`, `dateOfBirth`).
ESPN's `.../rankings` endpoint is **stale (~2021)** – implement `rankings_health()` that detects staleness
(e.g. its champions are not recent title-fight winners / its data predates recent events) and reports `stale`; never feed it to features.

```python
INFO: SourceInfo
def list_events(year: int, http=None) -> list[dict]   # [{"espn_id","name","start_iso","date","is_ufc_numbered_or_fn": bool}]
    # exclude Dana White's Contender Series / Road to UFC / non-UFC entries (flag them instead of guessing)
def event_card(espn_id: str, start_iso: str, http=None) -> dict
    # {"espn_id","name","date","venue","city","country","status": "pre"|"in"|"post","bouts":[CardBout]}
    # fighter refs: {"espn_id": str, "nationality": canonical_country|None}; winner_name for completed bouts.
    # completed events: cache FOREVER; future events: cache_ttl 6 h.
def upcoming_events(today: str, http=None) -> list[dict]   # event_card dicts for events dated >= today (this + next year)
def athlete(espn_id: str, http=None) -> dict | None        # {"espn_id","name","nationality","dob"}
def health_check(http=None) -> HealthResult
def rankings_health(http=None) -> HealthResult
```
Also implement (needed by the ingest fallback when the UFCStats mirror is unreachable):
`def completed_bouts_for_year(year, http=None) -> list[dict]` – flattened bouts of completed events with
`event_name, event_date, bout_order (0=main), weight_class, fighter1_name, fighter2_name, winner_name, method (canonical if available), round, is_title_bout (if detectable), scheduled_rounds, nationalities`.
Investigate which fields ESPN exposes for method/round (e.g. `status.result`, `details`) and document them.

## 4. Other source modules (each with `INFO`, `health_check`, pure parser + fetch function)

* `sources/octagon.py` – `https://api.octagon-api.com/rankings` (JSON list of categories with `champion` and `fighters`).
  `fetch_rankings() -> RankingsSnapshot` (source "octagon", `as_of_label=None`, note it carries **no date** → health
  status `stale` with message "freshness unverifiable" unless it agrees with the newest stored Wikipedia snapshot; implement
  `compare_with(snapshot) -> float` agreement ratio of champions).
* `sources/ufc_com.py` – official `https://www.ufc.com/rankings` HTML. From the development network this returns HTTP 403
  (CDN block of datacenter IPs) so the parser can only be built from knowledge of the page structure:
  `div.view-grouping` → header `div.view-grouping-header` (division), champion in `.rankings--athlete--champion h5 a`,
  rows `tbody tr` with `td.views-field-weight-class-rank` and `td.views-field-title a`. Build a realistic fixture by hand,
  validate output strictly (≥10 divisions with ≥10 fighters), raise `ParseError` otherwise. `fetch_rankings()`, `health_check()`.
* `sources/sherdog.py` – robots.txt allows crawling; be polite (`min_interval=3.0`). `parse_fighter_html(html) -> {"name","nationality","dob","birthplace"}`
  (`<strong itemprop="nationality">`), `search_fighter(name) -> list[{"name","url"}]` via `https://www.sherdog.com/stats/fightfinder?SearchTxt=...`
  (fetch a real results page to build the parser + fixture), `lookup_nationality(name, dob=None) -> dict|None`
  (only accept a result when the name matches exactly after `normalize_name`; if several match and dob is given, use dob).
* `sources/ufcstats_direct.py` – `http://ufcstats.com`. Currently serves a JS proof-of-work "Checking your browser"
  page (fixture `ufcstats/challenge_page.html`) – detect it and report `blocked` (**do not solve it**).
  If a real page is returned (it may work from home networks) parse upcoming events from
  `http://ufcstats.com/statistics/events/upcoming` (`tr.b-statistics__table-row`, link `a.b-link` = event name/URL,
  `span.b-statistics__date`, location in the next `td`). `fetch_upcoming_events() -> list[EventRecord]`, `health_check()`.
* `sources/nac.py` (update step `nac`, KnockoutCast 5.0 test #19, switched off) – Nevada Athletic Commission results
  PDFs, `https://www.boxing.nv.gov/results/{year}-results/` (2024 on; robots.txt disallows only `/episerver/`, `/ui/`,
  `/utils/`). `list_pdfs(html) -> [{"date", "url"}]` (MMA files only, date from the MM-DD-YY file name),
  `parse_results(pdftotext -layout text) -> [{"a", "b", "rounds", "referee"}]` with side `{"name", "hometown",
  "weight"}` (pure), `link_bouts(parsed, our_bouts)` (surname tokens, either corner order), `update(max_minutes=5)`:
  only PDFs dated on a completed UFC card held in Nevada are downloaded (3 s apart, cached for good); resumable
  (`nac_status`); needs poppler's `pdftotext` (otherwise records nothing). Rows in `nac_weighins`; read by
  `weighins_by_bout()`. The PDF appears days after the card: never a live fight-night input.
* `sources/wiki_base.py` (update step `wiki_base`, KnockoutCast 5.0 tests #16 / #20, switched off) – the English
  Wikipedia infobox "fighting out of" and "team" as of the latest revision strictly before a bout day (Action API,
  one request per read, section 0 only, through `wikidata.PoliteFetcher`). `parse_base(wikitext)`,
  `parse_team(wikitext)` (pure), `next_read(bout_days, reads)` (second bout; a year later when no article existed;
  else every 3 years), `update(max_minutes=30)`, `bases_by_bout()` / `teams_by_bout()` (the latest read on or before
  the bout's day). Rows in `fighter_bases`. Geocoding: `travel.py` with the offline `seed/geo_places.json.gz`
  (GeoNames, CC BY 4.0; rebuilt with `scripts/build_geo_places.py`).

## 5. `ufcpredictor/models/` (pure numerics – no DB/network)

Training data format ("choice sets"): every *group* is one (event, horizon) prediction problem;
each row is one candidate matchup; at most one row per group has `y=1` (the actual main event);
a group with no positive means the real main event was outside the candidate set ("other").

```python
X: pd.DataFrame          # float features, NaN allowed
y: np.ndarray[int]       # 0/1
groups: np.ndarray[int]  # group id per row; rows of a group are contiguous
offset: np.ndarray[float] | None   # additive utility offset (negative-sampling correction ln(1/q)); default 0
weight: np.ndarray[float] | None   # per-row weight, constant within a group (group weight); default 1

class ChoiceModel:                     # models/base.py
    name: str
    def fit(self, X, y, groups, *, offset=None, weight=None, X_val=None, y_val=None, groups_val=None) -> "ChoiceModel"
    def score(self, X) -> np.ndarray   # utility; higher = more likely. Must be finite for every row (handle NaN).
    def feature_importance(self) -> pd.DataFrame   # columns: feature, importance, method
    def contributions(self, X) -> pd.DataFrame | None   # per-row additive feature contributions to the score (for explanations)

# models/clogit.py
class ConditionalLogit(ChoiceModel):
    # McFadden conditional logit with an outside option ("other"):
    #   P(j|g) = exp(u_j) / (exp(alpha) + sum_k exp(u_k)),   u_j = x_j·beta + offset_j
    # MAP estimate with Gaussian prior (L2) via scipy.optimize L-BFGS with analytic gradient; vectorised group
    # log-sum-exp (np.add.reduceat / np.maximum.reduceat). Laplace approximation of the posterior (Hessian at MAP)
    # -> posterior_samples(n) and predictive intervals. Built-in LinearPreprocessor: median impute (fit on train),
    # missing-indicator columns for features with NaN in training, standardise, clip to ±6 sd.
    def __init__(self, l2: float = 1.0, max_iter: int = 500)
    alpha_: float; coef_: pd.Series  (index = transformed feature names); se_: pd.Series
    def predict_proba(self, X, groups) -> tuple[np.ndarray, np.ndarray]   # (p_rows, p_other per group in order of first appearance)
    def posterior_interval(self, X, groups, n_samples=200, level=0.8) -> tuple[np.ndarray, np.ndarray]  # per-row lo/hi prob
# models/sk_models.py
class BinaryLogistic(ChoiceModel)        # sklearn LogisticRegression (L2) on rows, same preprocessor; score = decision_function
class RandomForestChoice(ChoiceModel)    # sklearn RandomForestClassifier(class_weight="balanced_subsample"); score = logit(clipped proba); NaN -> train median
# models/gbm.py
class LGBMRanker(ChoiceModel)            # lightgbm lambdarank (query = group); early stopping on (X_val, y_val, groups_val) when given; native NaN; contributions via pred_contrib
class LGBMBinary(ChoiceModel)            # lightgbm binary
class XGBRanker(ChoiceModel)             # xgboost rank:pairwise (qid = group); native NaN
# models/baselines.py  (use these exact column names)
class RankHeuristic(ChoiceModel)         # score = 3*is_title_fight - 0.25*(rank_eff_best + rank_eff_worst)   (no learning; fit is a no-op)
class EloBaseline(ChoiceModel)           # score = elo_sum / 100
# models/calibration.py
class SoftmaxCalibrator:
    # Fit temperature T>0 and outside-option log-odds c on validation groups by maximum likelihood:
    #   P(j|g) = exp(s_j/T) / (exp(c) + sum_k exp(s_k/T))
    def fit(self, scores, y, groups) -> "SoftmaxCalibrator"
    def transform(self, scores, groups) -> tuple[np.ndarray, np.ndarray]   # (p_rows, p_other per group)
# models/ensemble.py
class LinearPool:      # weights on the simplex minimising validation log-loss (incl. the 'other' outcome)
    def fit(self, members: list[tuple[np.ndarray, np.ndarray]], y, groups) -> "LinearPool"
    def combine(self, members) -> tuple[np.ndarray, np.ndarray]
    weights_: np.ndarray
# models/metrics.py
def evaluate_choice(p_rows, p_other, y, groups, ks=(1, 3, 5)) -> dict
    # n_groups, top1/top3/top5 (true pair ranked within top-k; groups without a positive count as misses),
    # log_loss (mean -log P(actual outcome), where outcome is the positive row or 'other'), brier (multi-class incl. other),
    # mean_rank_true (ignoring groups without positive), p_other_mean, coverage (= share of groups with a positive),
    # calibration: reliability bins over all rows (10 bins on predicted prob, quantile or log-spaced), ece.
def fighter_marginals(p_rows, fighter1, fighter2, groups) -> pd.DataFrame    # columns group, fighter, p  (sum over pairs containing the fighter)
def evaluate_fighters(marg: pd.DataFrame, truth: dict[int, set[str]], ks=(1, 3, 5, 10)) -> dict
    # top-k hit (≥1 actual headliner within top-k), both-in-top-k, precision@2, recall@k, brier, log_loss (binary, per fighter row),
    # calibration bins, ece.
# models/registry.py
def save_model(obj, path: Path, metadata: dict) -> None    # joblib + JSON sidecar
def load_model(path: Path) -> tuple[obj, dict]
```
Include a numerical gradient check test for the conditional logit, a test that it recovers known coefficients on
simulated choice data, that offsets/weights work, that probabilities in each group plus p_other sum to 1, and tests for
every metric on hand-computed toy examples. Keep fits fast (≤ a few seconds on 300k rows × 80 features).

## 6. `ufcpredictor/insights.py` (stats explorer – reads DB tables, returns JSON-able dicts)

Reads `events`, `bouts`, `bout_stats`, `fighters` (and `ranking_entries` for current ranks if present).
Elo: compute with `features.elo.compute_elo` (cache the result per DB state, e.g. keyed on `COUNT(*)` + max date of bouts).
All functions take optional filters `since_year: int|None`, `until_year`, `division: str|None`, `min_fights: int` and never raise on empty DB
(return empty lists + `"note"`). Only completed bouts (exclude NC/overturned where relevant; say which in a `definitions` field).

```python
def overview() -> dict           # totals: events, bouts, fighters, countries, date range, overall method split, finish rate
def countries(since_year=None, min_fighters=3, min_fights=0) -> dict
    # per nationality: fighters, ufc_bouts, wins, losses, win_rate, finish_rate, ko_rate, sub_rate, champions_ever
    # (fighters who won a UFC title bout), title_fight_wins, active_fighters (fought within 2y of latest data), ranked_now,
    # mean_elo_active, top_fighters (3 by current Elo), plus a "score" for "best fighters" = mean Elo of the country's
    # top-5 active fighters (explain the definition in the response). Also unknown-nationality count.
def divisions(since_year=None) -> dict
    # per canonical division: bouts, ko_tko_rate, sub_rate, decision_rate, finish_rate, avg_fight_minutes,
    # first_round_finish_rate, sig_strikes_landed_per_min, takedowns_per_15, title_bouts, current_champion (from latest
    # rankings snapshot if present), knockdowns per fight
def trends(division=None) -> dict      # per year: events, bouts, finish/ko/sub/decision rates, avg fight minutes, sig str/min, share of events outside USA
def leaders(category: str, limit=20, since_year=None) -> dict
    # categories: wins, ko_wins, sub_wins, title_fight_wins, main_events, fights, win_streak (longest ever), elo_peak, elo_current (active),
    # finish_rate (min 8 fights), sig_strikes_landed, takedowns_landed, knockdowns
def methods_by_round(division=None, since_year=None) -> dict   # matrix method x round counts
def upsets(limit=20, since_year=None) -> dict   # biggest Elo upsets: winner's pre-fight win prob lowest
```
API routes will be `/api/insights/{overview|countries|divisions|trends|leaders|methods|upsets}` with the same query params.

Deep-dive sections live in `ufcpredictor/insights_deep.py` (same conventions: `filters`, `definitions`, `note`, `warnings`,
`data_as_of`, sample sizes on every number, minimum-sample rules; filters `since_year`, `until_year`, `division`):
`fighter_stats` (per-fighter career-rate leaderboards, `min_fights`, `limit`), `geography` (countries / regions, home vs away,
debuts, titles, head-to-head, fighters per million via the World Bank API cached 30 days; `min_fighters`), `striking`, `grappling`,
`rounds` (uses `bout_round_stats`), `events` (card position, Apex, altitude, layoffs, rematches), `physical` (reach / height,
stance, age) and `judging` (decision types, Elo favourites, home decisions, referees, `not_available`). Routes:
`/api/insights/{fighter_stats|geography|striking|grappling|rounds|events|physical|judging}`; the static export writes
`data/insights/<kind>.json`.
Tests: build a temporary DB (`configure(data_dir=tmp_path)` + `db.init_db()`), insert a small hand-made set of events/bouts/fighters,
and check numbers by hand.

## 7. HTTP API (FastAPI, served at `http://127.0.0.1:8000`, all JSON under `/api`)

Errors: non-2xx with body `{"error": {"type","component","message","hint","details","traceback"?}}` (traceback only in debug mode).
Every list payload may carry `"warnings": [str]`. Dates are `YYYY-MM-DD`, timestamps ISO-8601 UTC.

```ts
type FighterSummary = {
  fighter_id: string; name: string; nationality: string | null; division: string | null;
  rank: number | null;              // 0 = champion, 1..15, null = unranked/unknown
  rank_source: string | null;       // e.g. "wikipedia 2026-10-31" or "derived (Elo)"
  is_champion: boolean; is_interim_champion: boolean;
  ufc_record: string;               // "12-3-0 (1 NC)" UFC bouts only
  win_streak: number; loss_streak: number;
  last_fight: { date: string; event: string; opponent: string; result: "W"|"L"|"D"|"NC"; method: string | null; round: number | null } | null;
  days_since_last_fight: number | null;
  age: number | null; elo: number | null; elo_rank_division: number | null;
  main_events: number; title_fights: number; title_fight_wins: number; title_defenses: number;
  booked: { event: string; date: string | null; opponent: string | null; source: string } | null;   // known upcoming booking
  pageviews_monthly: number | null;   // average monthly Wikipedia views (last 3 full months)
};

GET /api/health -> { status: "ok"; version: string; debug: boolean; time: string; db_path: string; model_trained: boolean }

GET /api/dashboard -> {
  last_update: { finished_at: string | null; status: string | null };
  freshness: { source: string; status: string; data_as_of: string | null; last_success_at: string | null; stale: boolean; message: string | null }[];
  upcoming_events: UpcomingEvent[];
  champions: { division: string; fighter: FighterSummary | null; vacant: boolean; interim: FighterSummary | null; source: string }[];
  model: { trained: boolean; model_name: string | null; version: string | null; trained_at: string | null;
           backtest: { top1: number; top3: number; top5: number; log_loss: number; n_events: number; horizon_days: number } | null };
  warnings: string[];
}
type UpcomingEvent = {
  event_id: string; name: string; date: string | null; days_until: number | null; location: string | null; country: string | null;
  event_type: "numbered"|"fight_night"|"tuf_finale"|"special"; sources: string[];
  announced_main_event: { fighter1: string; fighter2: string; source: string } | null;
  top_prediction: { label: string; probability: number } | null;    // cached latest prediction if any
  confidence: "high" | "medium" | "low" | null;
};

GET /api/events/upcoming -> { events: UpcomingEvent[]; warnings: string[] }
GET /api/events/resolve?q=UFC%20337 -> { matches: { event_id: string | null; name: string; date: string | null; hypothetical: boolean; note: string }[] }

POST /api/predict  body { event: string; date?: string; country?: string; event_type?: string; top_n?: number }
 -> PredictionResult = {
  event: { event_id: string | null; name: string; date: string; date_estimated: boolean; location: string | null; country: string | null;
           event_type: string; hypothetical: boolean; notes: string[] };
  as_of: string; days_ahead: number;
  model: { name: string; version: string; trained_at: string; backtest_top1: number | null; backtest_top3: number | null };
  announced_main_event: { fighter1: string; fighter2: string; source: string; model_rank: number | null; model_probability: number | null } | null;
  matchups: {
    rank: number; fighter1: FighterSummary; fighter2: FighterSummary;
    probability: number;                      // calibrated P(this exact pairing headlines)
    probability_range: [number, number] | null;  // spread across component models / posterior interval
    division: string | null; is_title_fight: boolean; is_rematch: boolean;
    explanation: { summary: string;
                   factors_up: { label: string; detail: string; impact: number }[];
                   factors_down: { label: string; detail: string; impact: number }[];
                   championship: string; availability: string };
  }[];
  other_probability: number;                  // P(main event is a pairing not listed / outside candidate set)
  fighters: { fighter: FighterSummary; probability: number; most_likely_opponents: { name: string; probability: number }[] }[];
  data_warnings: string[];
  disclaimer: string;
}
GET /api/predictions/history -> { predictions: { id: number; created_at: string; event_name: string; event_date: string; top_pair: string; top_prob: number;
                                               main_event_announced: boolean; outcome_pair: string | null; outcome_rank: number | null; outcome_prob: number | null }[];
                                  summary: { n_scored: number; top1: number | null; top3: number | null } }

GET /api/fighters?q=&division=&active_only=true&limit=50 -> { fighters: FighterSummary[] }
GET /api/fighters/{fighter_id} -> {
  summary: FighterSummary;
  bio: { dob: string|null; height_in: number|null; reach_in: number|null; stance: string|null; nickname: string|null; nationality_source: string|null };
  fights: { date: string; event: string; event_id: string; opponent: string; opponent_id: string|null; result: "W"|"L"|"D"|"NC";
            method: string|null; round: number|null; time: string|null; weight_class: string|null; is_main_event: boolean; is_title_bout: boolean;
            elo_before: number|null; elo_after: number|null }[];        // newest first
  elo_history: { date: string; elo: number }[];
  rank_history: { date: string; division: string; rank: number }[];
  stats: { slpm: number|null; sapm: number|null; sig_acc: number|null; sig_def: number|null; td_avg: number|null; td_acc: number|null;
           td_def: number|null; sub_avg: number|null; kd_per_fight: number|null; finish_rate: number|null; ko_wins: number; sub_wins: number; dec_wins: number };
  trend: { date: string; slpm: number|null; sapm: number|null; elo: number }[];   // rolling last-3 fights
  headlining: { main_events: number; numbered_main_events: number; title_fights: number; title_fight_wins: number; title_defenses: number;
                reigns: { division: string; start: string; end: string|null; defenses: number; interim: boolean }[] };
  pageviews: { month: string; views: number }[];
}
GET /api/divisions -> { divisions: { division: string; champion: FighterSummary|null; interim: FighterSummary|null; ranked: FighterSummary[]; source: string; as_of: string|null }[] }

GET /api/model/performance -> {
  available: boolean; message: string | null;
  selected_model: string | null; generated_at: string | null; config: object;
  comparison: { model: string; top1: number; top3: number; top5: number; log_loss: number; brier: number; ece: number;
                fighter_top1: number; fighter_top5: number; n_events: number }[];        // primary horizon, all test years pooled
  by_horizon: { model: string; horizon_days: number; top1: number; top3: number; top5: number; log_loss: number }[];
  by_era: { era: string; model: string; n_events: number; top1: number; top3: number; top5: number; log_loss: number }[];
  by_event_type: { event_type: string; model: string; n_events: number; top1: number; top3: number; log_loss: number }[];
  by_year: { year: number; model: string; n_events: number; top1: number; top3: number; log_loss: number }[];
  calibration: { model: string; bins: { p_mean: number; freq: number; count: number }[]; ece: number }[];
  fighter_calibration: { model: string; bins: { p_mean: number; freq: number; count: number }[]; ece: number }[];
  feature_importance: { feature: string; label: string; importance: number; method: string }[];
  factor_analysis: { feature: string; label: string; correlation: number; headliner_rate_top_decile: number; headliner_rate_bottom_decile: number }[];
  candidate_recall: { horizon_days: number; pair_recall: number; fighter_recall: number }[];
  ablations: { name: string; description: string; top1: number; top3: number; log_loss: number }[];
  baselines_note: string;
}

GET /api/sources -> { sources: { source: string; description: string; role: string; status: string; last_attempt_at: string|null; last_success_at: string|null;
                                 last_error: string|null; records: number|null; data_as_of: string|null; notes: string|null; stale: boolean }[] }
  // source_status rows, then the open datasets and headlines (services.DATASETS: odds_history, rankings_history, news) once they
  // hold data; their notes carry the licence and credit shown on the Data Sources page. Hidden inputs are not listed.
GET /api/data/issues?severity= -> { issues: { id: number; created_at: string; component: string; severity: string; code: string; message: string; details: object }[] }
GET /api/diagnostics -> { network: { url: string; host: string; dns: string; status?: number; ok: boolean; challenge?: boolean; error?: string; latency_ms: number }[];
                         environment: { python: string; platform: string; packages: Record<string,string>; data_dir: string; debug: boolean };
                         database: { path: string; counts: Record<string, number>; size_bytes: number };
                         recent_fetches: { source: string; url: string; started_at: string; status_code: number|null; outcome: string; error: string|null; duration_ms: number }[] }
POST /api/jobs/{update|train|backtest|full}  -> { job_id: number }     (409 if a job is already running)
GET  /api/jobs/{id} -> { id; kind; status: "queued"|"running"|"succeeded"|"failed"; progress: number; message: string; started_at; finished_at; error: string|null; traceback: string|null; log: string[] }
GET  /api/jobs -> { jobs: Job[] }
GET  /api/logs?lines=200 -> { lines: string[] }
GET  /api/insights/... (see §6) -> exactly the dicts returned by insights.py
```

## 8. Static export: `data/nextfight/` (MatchCast, `ufcpredictor/matchcast.py`)

Written by `export.export_site` from `matchcast.export_payloads(matchcast.live_predictions())`; one file per active
roster fighter (`roster_status.on_roster = 1`), named with `export.safe_name(fighter_id)`. Probabilities are 0..1.

```ts
// data/nextfight/index.json
{
  model: { name: "MatchCast"; label: string };            // label e.g. "MatchCast 1.5"
  as_of: string;                                          // ISO UTC timestamp
  evaluation: { top1: number; top3: number; top5: number; n: number; horizon_days: number } ;  // backtest, values null before the first backtest
  fighters: { fighter_id: string; name: string; division: string|null; rank: number|null;      // rank 0 = champion, null = unranked
              booked: boolean;
              top: { opponent_id: string; name: string; p: number } | null }[];                  // null when booked / no candidates
}
// data/nextfight/<safe_name(fighter_id)>.json
{
  fighter: { fighter_id; name; division: string|null; rank: number|null; ufc_record: string|null;
             last_fight: { date; event; opponent; opponent_id: string|null; result: "W"|"L"|"D"|"NC"; method: string|null } | null };
  booked: { opponent: string|null; opponent_id: string|null; event: string|null; event_path: string|null; date: string|null } | null;
          // event / event_path / date are null when the booking comes from the rankings / roster "next fight" notes only
  as_of: string;
  model: { name: "MatchCast"; label: string };
  candidates: { opponent_id: string; name: string; division: string|null; rank: number|null; ufc_record: string|null;
                p: number; summary: string;                                   // one sentence
                factors_for: { label: string; detail: string }[];            // <= 4
                factors_against: { label: string; detail: string }[] }[];    // <= 3; candidates: top 10, [] when booked
  p_other: number | null;                                 // null when booked
  evaluation: { top1; top3; top5; n; horizon_days };      // same as index.json
  disclaimer: string;
}
```

`data/live_record.json` gains `nextfight_calls` (`{ fighter; fighter_id; opponent; opponent_id; predicted_at;
announced_at; days_early; rank; p; event; event_date }[]`, newest announcement first) and `nextfight_calls_count`.

## 9. Static export: `data/bonuses/` (BonusCast, `ufcpredictor/bonuscast.py`)

Written by `export.export_site` from `bonuscast.export_payloads(bonuscast.live_predictions())`; one file per upcoming
event with at least two announced bouts, named with `export.safe_name(event_id)` (the same key as `data/picks/`).
Probabilities are 0..1; on a card the `p_fotn` add up to the expected number of Fight of the Night bouts and the
`p_potn` to the expected number of bouts with a Performance of the Night (`expected`).

```ts
// data/bonuses/index.json
{
  model: { name: "BonusCast"; label: string };            // label e.g. "BonusCast 2.5"
  as_of: string;                                          // YYYY-MM-DD
  evaluation: Evaluation | null;                          // null before the first backtest
  events: { event_id: string; name: string; date: string; bouts: number; top_fotn: string | null }[];
}
// data/bonuses/<safe_name(event_id)>.json
{
  event: { event_id: string; name: string; date: string; path: string | null };   // path: /predictions/<slug>
  as_of: string;
  model: { name: "BonusCast"; label: string };
  expected: { fotn: number; potn: number };               // expected awarded bouts (mean of the last 20/30/50/80 cards of the
                                                          // bonus regime; the window chosen per award from the 3 previous years)
  bouts: { fighter1: { fighter_id: string | null; name: string }; fighter2: { fighter_id: string | null; name: string };
           is_main_event: boolean; card_position: number;  // 0 = main event
           title_fight: boolean; weight_class: string | null;
           p_fotn: number; p_potn: number; rank_fotn: number; rank_potn: number;   // rank 1 = most likely on the card
           fotn_reason: string; potn_reason: string;      // one line each (2.5: FOTN may name the fighters' styles)
           potn_lean: { fighter_id: string | null; name: string };      // the fighter more likely to earn the POTN
           missed_weight: string[] }[];                   // fighters who missed weight at the weigh-ins (not eligible)
  top_fotn: { fight: string; p: number; reason: string }[];              // top 3
  top_potn: { fight: string; p: number; lean: string; reason: string }[]; // top 4
  evaluation: Evaluation | null;
  disclaimer: string;
}
type Evaluation = { years: [number, number]; n_cards: number;
  fotn: { top1; precision_top2; hit_top2; log_loss; baselines: { uniform; main_event; card_position; finish_rate } };
  potn: { /* same keys */ } };
```

The first BonusCast 2.0 candidates tested on 2026-11-19 (ranking status, ESPN card segments, highlight-finish history;
METHODOLOGY section 13) were not adopted: they are computed internally but not exported.

**BonusCast 2.0** (internal version 3, 2026-11-19): only the window behind `expected` changed - it is chosen per award
and per year among 20 / 30 / 50 / 80 earlier cards from the three years before (was a fixed 30); the bout
probabilities on a card still add up to `expected`, and no ranking changed. The shape above is unchanged (no field
added or removed), so older readers keep working; only `model.label` now reads "BonusCast 2.0". Backtest, 2012-2026,
578 cards, log loss per bout against 1.5 (card-bootstrap 95% interval of the difference):

| | FOTN top-1 | FOTN top-2 prec. / hit | FOTN log loss | POTN top-1 | POTN top-2 prec. / hit | POTN log loss |
|---|---|---|---|---|---|---|
| BonusCast 1.5 (window 30) | 28.9% | 21.6% / 43.0% | 0.22272 | 43.1% | 38.8% / 64.2% | 0.49000 |
| **BonusCast 2.0** (window chosen per year) | 28.9% | 21.6% / 43.0% | **0.22261** (lower in 10 of 15 years; -0.00029 to +0.00004) | 43.1% | 38.8% / 64.2% | **0.48987** (7 of 15; -0.00059 to +0.00034) |

Rejected for 2.0 (METHODOLOGY section 13 has every row): a tuned scorer chosen inside each training window - the
logistic regression's C, LightGBM (45 settings, and a 2-3 leaf version), logistic + boosted trees, within-card centred
inputs, one pool of logistic and LightGBM - with the 1.5 inputs, with each switched-off group (ranking, card segments,
highlight finishes) and with all three, plus a per-group penalty; none gave a clear gain (closest, POTN only:
highlight finishes with a tuned C, 0.48950 but lower in only 7 of 15 years, interval -0.00198 to +0.00100, POTN top-1
42.1% vs 43.1%). For K: a decay half-life (FOTN 0.22263, POTN 0.49001), and windows fixed on the test years (not a
fair test).

**BonusCast 2.5** (internal version 4, 2026-11-19, batch 4d): the Fight of the Night scorer also reads both fighters'
fighting styles (`styles.py`, as of the event: striking volume, striker vs striker, two high-volume strikers,
grapplers in the bout, submission threat, striker vs grappler; METHODOLOGY section 13). The shape above is unchanged
(no field added or removed); `model.label` reads "BonusCast 2.5", the `p_fotn` / `rank_fotn` values move, and
`fotn_reason` (and so `top_fotn[].reason`) can now be a style line - "Two high-volume strikers: A and B throw 12 and 11
significant strikes a minute", "Striker vs striker: A and B both do most of their work on the feet", "High-volume
styles: 24 significant strikes thrown per minute between them", "Striker vs grappler: A (pressure striker) against B
(wrestler)" or "Submission threats: 3.1 submission attempts per 15 minutes between them". No style label or axis is
exported as a field. POTN (`p_potn`, `rank_potn`, `potn_reason`, `potn_lean`) is computed exactly as in 2.0. Backtest,
2012-2026, 578 cards, against 2.0:

| | FOTN top-1 | FOTN top-2 prec. / hit | FOTN log loss | POTN |
|---|---|---|---|---|
| BonusCast 2.0 | 28.9% | 21.6% / 43.0% | 0.22261 | 43.1% top-1, 0.48987 |
| **BonusCast 2.5** | **29.3%** | **22.4% / 44.5%** | **0.22175** (lower in 13 of 15 years; -0.00171 to +0.00004) | unchanged |

Tested for 2.5 and not adopted: the style inputs in the POTN scorer (all eight 0.49050; the best single group, grapplers
in the bout, 0.48981 in 7 of 15 years, interval -0.00044 to +0.00035), and six smaller FOTN sets (METHODOLOGY section 13).

`data/pages/event/<slug>.json` (upcoming events) gains `bonuses: { model; intro; fotn: { fight; p; line }[]; potn:
{ fight; p; line }[] }` and `data/pages/fight/<slug>.json` gains `bonus: { model; p_fotn; p_potn; line; reasons: string[] }`
(`seo.bonus_section` / `seo.bonus_bout`; the React pages show `model` and the lines verbatim - the same text as the
prerendered HTML). `data/live_record.json` gains `bonus: { n_events; fotn_top1_hits; potn_top2_hits; potn_top2_picks;
recent_events: { event_name; event_date; fotn_pick; fotn_p; fotn_hit; fotn_winner; potn_top2_hits }[] } | null`.

## 10. Log-only collectors (no model reads them yet)

Both run every pipeline run (daily and fight-night) as update steps placed before `finalize`, make a few requests,
and **never fail the run**: every error is caught, recorded in `collector_runs` (`collector`, `started_at`, `status` =
`ok | robots_disallowed | offline | error`, `n_rows`, `message`) and the step returns normally. Neither registers a
`source_status` row or writes `data_issues`. Their tables live in `data/ufc.sqlite3`, so they persist between
workflow runs exactly like `pick_log`: the Actions cache of `data/`, plus the `data-backup` release asset (a
`sqlite3` backup of the whole database, restored when the cache is lost).

### 10a. `ufcpredictor/sources/youtube_feed.py` (step `youtube_views`) - future BonusCast / CardCast input

* Source: the official UFC channel's Atom feed `https://www.youtube.com/feeds/videos.xml?channel_id=UCvgfXK4nTYKudb0rFR6noLA`
  (no key; ~15 latest uploads with `media:statistics views` and `media:starRating count` = likes).
* **robots.txt (2026-11-19): `Disallow: /feeds/videos.xml` for `User-agent: *`.** The fetch goes through `HttpClient`,
  which checks robots.txt first, so while that rule stands every run logs `robots_disallowed` and no snapshot. Nothing
  works around it; the collector starts logging by itself if the rule is lifted.
* `parse_feed(xml) -> [{video_id, title, published, views, likes}]` (pure; `likes` None when the feed has no rating;
  raises `FeedParseError` on non-Atom / DOCTYPE input). `update(progress=None, client=None) -> dict` (never raises).
* `youtube_video_stats(video_id, fetched_at, title, published, views, likes)`: append-only, one row per video per run
  (`fetched_at` = the run's UTC timestamp). Fetched with `cache_ttl=None`, so a stale cached copy is never logged.
* `youtube_video_links(video_id, event_id, bout_id, fighter_ids JSON, method, linked_at)`: `TitleLinker` re-links
  videos seen in the last 120 days on every run, offline. `UFC 3xx` -> event (exactly one event with that number);
  `A vs B` -> the bout whose two fighters match both sides (full name, surname-first order, or surname), preferring
  that event, then bouts within 200 days of the upload; several bouts of one pair (rematch) -> fighters only, no bout;
  several different pairs -> nothing. Otherwise exact full names (one owner) -> `fighter_ids`. Unsure -> NULL.

### 10b. `ufcpredictor/market_benchmark.py` (step `hidden_benchmark`) - INTERNAL ONLY

Hidden benchmark for MatchCast (#25) and CrownCast's 1-year view (#30): Polymarket prices of UFC "Who will X fight
next?" and division-champion questions. **Never public:** no export file, UI text, SEO page or site doc may contain
these prices, market names, or the platform's name, and the site never links to prediction markets or sportsbooks.
`export.py` and the public modules never import this module (asserted in `tests/test_collectors.py`, which also exports
a site from a database holding these tables and checks no file mentions them). User-visible strings (step name,
progress messages, CLI output, the `track` summary key) say "hidden benchmark".

* Source: the public read-only Gamma API `https://gamma-api.polymarket.com` (no key). robots.txt answers 404 (no
  rules; `polymarket.com/robots.txt` allows everything). Per run: robots.txt, `GET /events?tag_slug=ufc&closed=false
  &limit=50&offset=..` (50 open UFC events on 2026-11-19; pages above 50 require gzip) and at most 8 `GET /events/{id}`
  for events that left the open listing, to read their resolution. Fetched by a small dedicated client (20 s timeout,
  no retries, robots.txt checked) instead of `HttpClient`, deliberately: `HttpClient` writes every URL to `fetch_log`,
  which the app's Diagnostics page shows.
* `classify_event(title)`: `next_fight` ("Who will X fight next?"), `division_champion` ("Who will be UFC <division>
  champion at the end of <year>?") or `title_window` ("Who will become a UFC champion in <year>?"); anything else
  (bouts, pound-for-pound, props) is ignored. `parse_outcomes(event)`: one binary market per outcome; placeholders
  ("Fighter A", "Placeholder B") and unlaunched outcomes are dropped; "Other" is kept (`is_other = 1`, never mapped);
  resolution = closed with a price of exactly 0 / 1.
* `polymarket_markets` (one row per outcome: kind, subject / outcome name and fighter id, division, end date,
  `resolved_yes`, `resolved_at`). Fighter ids come from `FighterIndex.resolve` and are kept only for `exact`,
  `exact+context` or `variant` matches (misspellings stay NULL). `polymarket_prices(market_id, fetched_at, price_yes,
  best_bid, best_ask, last_trade)`: append-only snapshot of every open outcome per run.
* `benchmark_model_probs(market_id, made_on, model, p, model_version, note, made_at)`: the model's number for the same
  question on the same UTC day, written by the `track` step: `snapshot_matchcast(live)` from `matchcast.track` (uses
  `live_predictions(..., keep_all=True)`, whose extra `p_all` holds every candidate's probability; booked fighters and
  opponents outside the candidates get `p = NULL` with a note) and `snapshot_crowncast()` from `live_record.run`
  (`p_within["1"]`; current champions and fighters outside the forecast get NULL).
* `evaluate(write=True, min_lead_days=1)` / `python -m ufcpredictor benchmark [--collect] [--snapshot]`: on resolved
  questions only, same-day (price, model) pairs at least `min_lead_days` before resolution; each question counts once
  (mean of its daily losses, plus its last pair alone). Brier score and log loss (clipped to [1e-4, 1 - 1e-4]),
  model vs benchmark, by model, with coverage counts and a CrownCast `one_year` subset (question windows ending
  300-430 days after the pair). Questions without a model number are dropped for both sides. Written to
  `data/artifacts/internal/hidden_benchmark_eval.json`, which nothing exports. Caveats: CrownCast's number is "first
  UFC title (undisputed or interim) within a year", the questions ask "undisputed champion on a date"; "fight next"
  resolves on the official announcement.
