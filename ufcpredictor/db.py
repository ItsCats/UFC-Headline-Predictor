"""SQLite persistence layer.

* Automatic initialisation: :func:`init_db` is idempotent and is called by every
  entry point (CLI, API startup, tests).
* Short-lived connections (one per unit of work) so the FastAPI thread-pool and the
  background job thread never share a connection. WAL mode lets readers proceed
  while an update job writes.
* Every row coming from the internet carries ``source`` and ``retrieved_at``.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .config import get_settings

SCHEMA_VERSION = 1

SCHEMA = r"""
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

-- Health/status of every data source (one row per source).
CREATE TABLE IF NOT EXISTS source_status (
    source TEXT PRIMARY KEY,
    description TEXT,
    role TEXT,
    status TEXT NOT NULL DEFAULT 'unknown',   -- ok | degraded | stale | blocked | down | disabled | unknown
    last_attempt_at TEXT,
    last_success_at TEXT,
    last_error TEXT,
    last_error_traceback TEXT,
    records INTEGER,
    data_as_of TEXT,                          -- newest date covered by the data
    notes TEXT
);

-- Every HTTP request (cache hits included) for diagnostics.
CREATE TABLE IF NOT EXISTS fetch_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT,
    url TEXT,
    started_at TEXT,
    duration_ms INTEGER,
    status_code INTEGER,
    bytes INTEGER,
    outcome TEXT,          -- ok | cache | not_modified | stale_cache | http_error | timeout | conn_error | challenge | robots_disallowed
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_fetch_log_source ON fetch_log(source, id);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,      -- UFCStats id for completed events; 'espn:<id>' / 'wiki:<title>' for scheduled ones
    name TEXT NOT NULL,
    date TEXT NOT NULL,             -- YYYY-MM-DD (local event date)
    location_raw TEXT,
    city TEXT,
    region TEXT,
    country TEXT,                   -- canonical country name (see ingest.normalize.canonical_country)
    venue TEXT,
    event_type TEXT,                -- numbered | fight_night | tuf_finale | special
    event_number INTEGER,           -- e.g. 334 for 'UFC 334'
    status TEXT NOT NULL DEFAULT 'completed',   -- completed | scheduled | cancelled
    espn_id TEXT,
    wiki_title TEXT,
    ufcstats_url TEXT,
    source TEXT,
    retrieved_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_date ON events(date);

CREATE TABLE IF NOT EXISTS fighters (
    fighter_id TEXT PRIMARY KEY,    -- UFCStats fighter id
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL,
    nickname TEXT,
    dob TEXT,
    height_in REAL,
    reach_in REAL,
    stance TEXT,
    weight_lbs REAL,
    nationality TEXT,               -- canonical country name
    nationality_source TEXT,
    espn_id TEXT,
    wiki_title TEXT,
    sherdog_url TEXT,
    ufcstats_url TEXT,
    source TEXT,
    retrieved_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_fighters_name_norm ON fighters(name_norm);

CREATE TABLE IF NOT EXISTS fighter_aliases (
    alias_norm TEXT NOT NULL,
    fighter_id TEXT NOT NULL,
    source TEXT,
    PRIMARY KEY (alias_norm, fighter_id)
);

CREATE TABLE IF NOT EXISTS bouts (
    bout_id TEXT PRIMARY KEY,       -- UFCStats fight id
    event_id TEXT NOT NULL,
    bout_order INTEGER NOT NULL,    -- 0 = main event, 1 = co-main, ...
    is_main_event INTEGER NOT NULL DEFAULT 0,
    fighter1_id TEXT,
    fighter2_id TEXT,
    fighter1_name TEXT NOT NULL,
    fighter2_name TEXT NOT NULL,
    winner_id TEXT,                 -- NULL for draw / no contest
    result TEXT,                    -- win | draw | nc
    method TEXT,                    -- KO/TKO | SUB | DEC_U | DEC_S | DEC_M | DQ | OVERTURNED | CNC | OTHER
    method_raw TEXT,
    round INTEGER,
    time_sec INTEGER,               -- time in the final round
    total_time_sec INTEGER,         -- total fight time
    scheduled_rounds INTEGER,
    time_format TEXT,
    weight_class TEXT,              -- canonical division (see ingest.normalize.canonical_division)
    weight_class_raw TEXT,
    is_title_bout INTEGER NOT NULL DEFAULT 0,
    is_interim_title INTEGER NOT NULL DEFAULT 0,
    is_womens INTEGER NOT NULL DEFAULT 0,
    referee TEXT,
    details TEXT,
    source TEXT,
    retrieved_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_bouts_event ON bouts(event_id);
CREATE INDEX IF NOT EXISTS ix_bouts_f1 ON bouts(fighter1_id);
CREATE INDEX IF NOT EXISTS ix_bouts_f2 ON bouts(fighter2_id);

-- Per-fighter totals for a bout (summed over rounds).
CREATE TABLE IF NOT EXISTS bout_stats (
    bout_id TEXT NOT NULL,
    fighter_id TEXT NOT NULL,
    kd INTEGER, sig_landed INTEGER, sig_attempted INTEGER,
    total_landed INTEGER, total_attempted INTEGER,
    td_landed INTEGER, td_attempted INTEGER,
    sub_att INTEGER, rev INTEGER, ctrl_sec INTEGER,
    head_landed INTEGER, body_landed INTEGER, leg_landed INTEGER,
    distance_landed INTEGER, clinch_landed INTEGER, ground_landed INTEGER,
    PRIMARY KEY (bout_id, fighter_id)
);

-- Rankings snapshots (current + historical point-in-time revisions).
CREATE TABLE IF NOT EXISTS rankings_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,           -- wikipedia | ufc.com | octagon
    published_at TEXT NOT NULL,     -- ISO UTC: when this snapshot became public (wiki revision timestamp / fetch time)
    revision_id TEXT,               -- wiki revid (unique per source)
    as_of_label TEXT,               -- e.g. 'Rankings released on October 31, 2026'
    system TEXT,                    -- media | meta
    retrieved_at TEXT,
    n_entries INTEGER,
    UNIQUE (source, revision_id)
);
CREATE INDEX IF NOT EXISTS ix_rank_snap_pub ON rankings_snapshots(published_at);

CREATE TABLE IF NOT EXISTS ranking_entries (
    snapshot_id INTEGER NOT NULL,
    division TEXT NOT NULL,         -- canonical division or 'P4P' / "Women's P4P"
    rank INTEGER NOT NULL,          -- 0 = champion, 1..15 contenders
    is_champion INTEGER NOT NULL DEFAULT 0,
    is_interim INTEGER NOT NULL DEFAULT 0,
    fighter_name TEXT NOT NULL,
    fighter_id TEXT,                -- resolved UFCStats id (NULL if unresolved)
    wiki_title TEXT,
    nationality TEXT,
    record_text TEXT,
    next_fight_event TEXT,
    next_fight_opponent TEXT,
    note TEXT,
    PRIMARY KEY (snapshot_id, division, rank, fighter_name)
);
CREATE INDEX IF NOT EXISTS ix_rank_entries_fighter ON ranking_entries(fighter_id);

-- Wikipedia article resolution + monthly pageviews (popularity signal).
CREATE TABLE IF NOT EXISTS wiki_titles (
    fighter_id TEXT PRIMARY KEY,
    wiki_title TEXT,                -- NULL = no article found
    resolved_via TEXT,
    checked_at TEXT
);
CREATE TABLE IF NOT EXISTS pageviews (
    wiki_title TEXT NOT NULL,
    month TEXT NOT NULL,            -- YYYY-MM
    views INTEGER NOT NULL,
    PRIMARY KEY (wiki_title, month)
);
CREATE TABLE IF NOT EXISTS pageviews_fetch (
    wiki_title TEXT PRIMARY KEY,
    fetched_through TEXT,           -- last complete month fetched (YYYY-MM)
    fetched_at TEXT,
    status TEXT                     -- ok | missing | error
);
-- Wikidata profiles (sources/wikidata.py): item, birthplace, residence, citizenship, other-language articles, and
-- the monthly pageviews of those articles (English views stay in ``pageviews``; ``fighter_pageviews`` unions both).
CREATE TABLE IF NOT EXISTS wikidata_fighters (
    fighter_id TEXT PRIMARY KEY,
    qid TEXT,                        -- NULL = no item matched (skipped, never guessed)
    enwiki_title TEXT,
    matched_via TEXT,                -- enwiki article | exact name | not matched
    birth_place_qid TEXT,
    residence_qids TEXT,             -- JSON list
    citizenship_qids TEXT,           -- JSON list
    sport_country_qid TEXT,          -- P1532 country for sport
    n_wikipedias INTEGER,
    checked_at TEXT
);
CREATE TABLE IF NOT EXISTS wiki_sitelinks (
    fighter_id TEXT NOT NULL,
    lang TEXT NOT NULL,              -- Wikipedia language code (en, pt, es, ...)
    title TEXT NOT NULL,
    qid TEXT,
    PRIMARY KEY (fighter_id, lang)
);
CREATE TABLE IF NOT EXISTS wikidata_places (
    qid TEXT PRIMARY KEY, label TEXT, country_qid TEXT, country TEXT
);
CREATE TABLE IF NOT EXISTS wikidata_countries (
    qid TEXT PRIMARY KEY, label TEXT, name TEXT          -- name = project spelling (normalize.canonical_country)
);
CREATE TABLE IF NOT EXISTS wiki_pageviews (
    project TEXT NOT NULL,           -- e.g. pt.wikipedia
    title TEXT NOT NULL,
    month TEXT NOT NULL,             -- YYYY-MM
    views INTEGER NOT NULL,
    PRIMARY KEY (project, title, month)
);
CREATE TABLE IF NOT EXISTS wiki_pageviews_fetch (
    project TEXT NOT NULL, title TEXT NOT NULL,
    fetched_through TEXT, fetched_at TEXT,
    status TEXT,                     -- ok | missing | error
    PRIMARY KEY (project, title)
);
-- Dated social-media follower counts of the fighters' Wikidata items (P8687 with a P585 point-in-time qualifier;
-- sources/wikidata.py update_followers). Only values dated before a prediction's cutoff are used.
CREATE TABLE IF NOT EXISTS wikidata_followers (
    fighter_id TEXT NOT NULL,
    qid TEXT,
    platform TEXT NOT NULL,          -- x | instagram | youtube | tiktok | facebook | other
    account TEXT,
    point_in_time TEXT NOT NULL,     -- YYYY-MM-DD (end of the month / year for coarser dates)
    followers INTEGER NOT NULL,
    PRIMARY KEY (fighter_id, platform, point_in_time)
);
CREATE TABLE IF NOT EXISTS wikidata_followers_state (
    fighter_id TEXT PRIMARY KEY, qid TEXT, checked_at TEXT, n_values INTEGER
);
-- Contract status sentences of the fighters' English Wikipedia articles (sources/contract_status.py): what an
-- article said about the fighter's UFC contract, dated by the first revision that contained the sentence.
CREATE TABLE IF NOT EXISTS contract_notes (
    fighter_id TEXT NOT NULL,
    kind TEXT NOT NULL,              -- last_fight | resigned | free_agent | released
    event_date TEXT,                 -- the date the sentence gives (YYYY-MM-DD; month / year precision -> 1st)
    sentence_key TEXT NOT NULL,      -- normalised sentence (identifies it across revisions)
    sentence TEXT,
    visible_from TEXT,               -- timestamp of the first revision found to contain it (NULL = not dated yet)
    revid INTEGER,
    PRIMARY KEY (fighter_id, sentence_key)
);
CREATE TABLE IF NOT EXISTS contract_state (
    fighter_id TEXT PRIMARY KEY, wiki_title TEXT, revid INTEGER, parser_version TEXT, checked_at TEXT,
    n_notes INTEGER, n_dated INTEGER
);
-- Venue capacity (Wikipedia venue articles linked from the event infoboxes; sources/venues.py).
CREATE TABLE IF NOT EXISTS venue_capacity (
    venue_title TEXT PRIMARY KEY,    -- Wikipedia article of the venue
    capacity INTEGER,                -- seats for combat sports / basketball / the largest listed configuration
    capacity_text TEXT, revid INTEGER, checked_at TEXT
);
CREATE TABLE IF NOT EXISTS event_venues (
    event_id TEXT PRIMARY KEY, venue_title TEXT, source_revid INTEGER
);
-- Monthly views per fighter and language (en from pageviews via wiki_titles, the others via wiki_sitelinks).
CREATE VIEW IF NOT EXISTS fighter_pageviews AS
    SELECT w.fighter_id, 'en' AS lang, p.month, p.views FROM wiki_titles w JOIN pageviews p ON p.wiki_title = w.wiki_title
    UNION ALL
    SELECT s.fighter_id, s.lang, v.month, v.views FROM wiki_sitelinks s
      JOIN wiki_pageviews v ON v.project = s.lang || '.wikipedia' AND v.title = s.title
     WHERE s.lang != 'en';

-- Nationality evidence from several sources (resolved into fighters.nationality).
CREATE TABLE IF NOT EXISTS nationality_evidence (
    fighter_id TEXT NOT NULL,
    source TEXT NOT NULL,
    nationality TEXT NOT NULL,
    retrieved_at TEXT,
    PRIMARY KEY (fighter_id, source)
);

-- Announced bouts on scheduled events.
CREATE TABLE IF NOT EXISTS scheduled_bouts (
    event_id TEXT NOT NULL,
    source TEXT NOT NULL,
    bout_order INTEGER NOT NULL,    -- 0 = main event when the source marks it, otherwise card position
    is_main_event INTEGER NOT NULL DEFAULT 0,
    fighter1_name TEXT NOT NULL,
    fighter2_name TEXT NOT NULL,
    fighter1_id TEXT,
    fighter2_id TEXT,
    weight_class TEXT,
    first_seen_at TEXT,
    last_seen_at TEXT,
    PRIMARY KEY (event_id, source, fighter1_name, fighter2_name)
);

-- Point-in-time state of numbered-event Wikipedia articles (rumour/report signal), per horizon.
CREATE TABLE IF NOT EXISTS roster_status (
    fighter_id TEXT PRIMARY KEY,
    on_roster INTEGER NOT NULL,      -- listed under "Debuted fighters" of 'List of current UFC fighters'
    roster_division TEXT,
    status_note TEXT,                -- the article's "result / next fight / status" text
    departure_reason TEXT,           -- 'Retired' / 'Released' when listed under recent releases and retirements
    departure_date TEXT,
    first_missing_at TEXT,           -- first update at which the fighter was no longer listed
    last_listed_at TEXT,
    suspended_until TEXT,            -- anti-doping suspension: eligible to fight again on this date
    source_revision TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS roster_snapshots (
    snapshot_date TEXT PRIMARY KEY,  -- grid date (1st / 15th of the month) or the live update date
    revid INTEGER,
    rev_timestamp TEXT,              -- the revision used was published before snapshot_date
    n_listed INTEGER, n_matched INTEGER, n_unresolved INTEGER,
    has_status INTEGER,              -- the revision has a result / next fight / status column (2018+)
    ok INTEGER,                      -- parsed to a plausible roster (>= MIN_ROSTER fighters)
    retrieved_at TEXT
);
CREATE TABLE IF NOT EXISTS roster_history (
    snapshot_date TEXT NOT NULL,
    fighter_id TEXT NOT NULL,        -- listed on the roster in that revision
    setback_date TEXT,               -- injury / withdrawal / cancelled-bout note in the status cell (dated)
    status_note TEXT,
    PRIMARY KEY (snapshot_date, fighter_id)
);
CREATE TABLE IF NOT EXISTS bout_round_stats (
    bout_id TEXT NOT NULL,
    fighter_id TEXT NOT NULL,
    round INTEGER NOT NULL,
    kd INTEGER, sig_landed INTEGER, sig_attempted INTEGER, total_landed INTEGER, total_attempted INTEGER,
    td_landed INTEGER, td_attempted INTEGER, sub_att INTEGER, rev INTEGER, ctrl_sec INTEGER,
    head_landed INTEGER, body_landed INTEGER, leg_landed INTEGER,
    distance_landed INTEGER, clinch_landed INTEGER, ground_landed INTEGER,
    PRIMARY KEY (bout_id, fighter_id, round)
);
CREATE TABLE IF NOT EXISTS withdrawals (
    event_id TEXT NOT NULL,
    fighter_id TEXT NOT NULL,        -- the fighter whose roster note reports the change
    opponent TEXT,
    note_date TEXT NOT NULL,         -- date the withdrawal was reported
    event_date TEXT,
    days_before INTEGER,
    reason TEXT,                     -- category (Injury, Illness / medical, Weight / weight cut, ...)
    reason_text TEXT,
    event_type TEXT,
    note TEXT,
    PRIMARY KEY (event_id, fighter_id, note_date)
);
-- Fight-week notes of the Wikipedia event articles (ufcpredictor/fight_week.py): weight misses, late replacements.
CREATE TABLE IF NOT EXISTS weight_misses (
    event_id TEXT NOT NULL,
    fighter_id TEXT NOT NULL,
    event_date TEXT,
    bout_id TEXT,                    -- NULL for a bout that has not happened yet
    pounds_over REAL,                -- NULL when the article gives no weight
    source TEXT,                     -- 'wikipedia:<article title>'
    sentence TEXT,
    PRIMARY KEY (event_id, fighter_id)
);
CREATE TABLE IF NOT EXISTS bout_changes (
    event_id TEXT NOT NULL,
    fighter_id TEXT NOT NULL,        -- the replacement (the fighter who stepped in)
    event_date TEXT,
    bout_id TEXT,
    report_date TEXT,                -- latest dated source cited for the sentence
    days_before INTEGER,             -- event date minus report date (NULL = undated)
    source TEXT,
    sentence TEXT,
    PRIMARY KEY (event_id, fighter_id)
);
-- Booking notes of the event articles (ufcpredictor/booking_notes.py): pairings booked for the event
-- that fell through, and bouts billed as title eliminators. visible_from = date of the latest cited report (<= event).
CREATE TABLE IF NOT EXISTS bout_cancellations (
    event_id TEXT NOT NULL, event_date TEXT,
    fighter1_id TEXT NOT NULL, fighter2_id TEXT NOT NULL,     -- sorted
    visible_from TEXT, report_date TEXT, was_main INTEGER, sentence TEXT,
    PRIMARY KEY (event_id, fighter1_id, fighter2_id)
);
CREATE TABLE IF NOT EXISTS bout_billing (
    event_id TEXT NOT NULL, event_date TEXT, bout_id TEXT,
    fighter1_id TEXT NOT NULL, fighter2_id TEXT NOT NULL,
    kind TEXT NOT NULL,              -- eliminator
    sentence TEXT,
    PRIMARY KEY (event_id, fighter1_id, fighter2_id, kind)
);
CREATE TABLE IF NOT EXISTS booking_notes_state (
    event_id TEXT PRIMARY KEY, title TEXT, revid INTEGER, parser_version TEXT, checked_at TEXT,
    n_cancelled INTEGER, n_billing INTEGER
);
CREATE TABLE IF NOT EXISTS fight_week_state (
    title TEXT PRIMARY KEY,          -- Wikipedia article
    event_id TEXT, event_date TEXT, revid INTEGER, parser_version TEXT, checked_at TEXT,
    misses INTEGER, changes INTEGER
);
-- Fight-night bonuses of the Wikipedia event articles (ufcpredictor/bonuses.py). award: fotn (fighter_id NULL, the
-- bout) | potn (Performance of the Night; Knockout / Submission of the Night before 2014, label keeps the wording).
CREATE TABLE IF NOT EXISTS bonus_awards (
    event_id TEXT NOT NULL,
    bout_id TEXT NOT NULL,
    fighter_id TEXT,
    award TEXT NOT NULL,
    label TEXT,
    event_date TEXT,
    source TEXT
);
CREATE INDEX IF NOT EXISTS ix_bonus_awards_event ON bonus_awards(event_id);
CREATE TABLE IF NOT EXISTS bonus_state (
    title TEXT PRIMARY KEY,          -- Wikipedia article
    event_id TEXT, event_date TEXT, revid INTEGER, parser_version TEXT, checked_at TEXT,
    has_section INTEGER, fotn INTEGER, potn INTEGER, unmatched INTEGER, unmatched_names TEXT
);
-- BonusCast predictions logged before each card (one row per bout, the latest before the event) and their scores.
CREATE TABLE IF NOT EXISTS bonus_log (
    event_id TEXT NOT NULL,
    pair TEXT NOT NULL,              -- the two fighter ids, sorted, joined by '|'
    event_name TEXT, event_date TEXT, made_at TEXT,
    fighter1_id TEXT, fighter2_id TEXT, fighter1_name TEXT, fighter2_name TEXT,
    p_fotn REAL, p_potn REAL, rank_fotn INTEGER, rank_potn INTEGER, model_version TEXT,
    status TEXT,                     -- NULL (pending) | scored | not_fought
    fotn INTEGER, potn INTEGER, scored_at TEXT,
    PRIMARY KEY (event_id, pair)
);
CREATE TABLE IF NOT EXISTS pre_ufc_records (
    fighter_id TEXT PRIMARY KEY,
    wiki_title TEXT,
    as_of TEXT,                      -- UFC debut date (record read as of the day before); NULL = not debuted yet
    revid INTEGER,
    has_record INTEGER,
    n_fights INTEGER, wins INTEGER, losses INTEGER, draws INTEGER, nc INTEGER,
    ko_wins INTEGER, sub_wins INTEGER, dec_wins INTEGER, ko_losses INTEGER, sub_losses INTEGER,
    streak INTEGER, first_fight TEXT,
    rows_json TEXT,
    parser_version TEXT,
    retrieved_at TEXT
);
CREATE TABLE IF NOT EXISTS espn_physicals (
    fighter_id TEXT PRIMARY KEY,
    height_in REAL, reach_in REAL, stance TEXT, dob TEXT,
    fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS espn_fight_log (       -- non-UFC professional fights before the UFC debut (ESPN)
    fighter_id TEXT NOT NULL,
    comp_id TEXT NOT NULL,
    espn_id TEXT, league TEXT, date TEXT, result TEXT, method TEXT, opp_espn_id TEXT, round INTEGER,
    PRIMARY KEY (fighter_id, comp_id)
);
CREATE TABLE IF NOT EXISTS espn_log_status (
    fighter_id TEXT PRIMARY KEY,
    espn_id TEXT, debut TEXT, n_fights INTEGER, done_at TEXT, version TEXT
);
CREATE TABLE IF NOT EXISTS pick_log (
    event_id TEXT NOT NULL,
    pair TEXT NOT NULL,              -- the two fighter ids, sorted, joined by '|'
    kind TEXT NOT NULL,              -- 'first' (never overwritten) | 'last' (latest pick before fight night)
    event_name TEXT, event_date TEXT,
    fighter1_id TEXT, fighter2_id TEXT, fighter1_name TEXT, fighter2_name TEXT,
    is_main_event INTEGER,
    made_at TEXT, days_ahead INTEGER,
    winner_id TEXT, winner_name TEXT, p_win REAL, method TEXT, p_method REAL, round INTEGER,
    payload TEXT,
    status TEXT,                     -- NULL (pending) | scored | no_contest_or_cancelled
    actual_winner_id TEXT, actual_method TEXT, actual_round INTEGER,
    winner_hit INTEGER, method_hit INTEGER, round_hit INTEGER,
    scored_at TEXT,
    PRIMARY KEY (event_id, pair, kind)
);
-- the last prediction payload of a card before its first bout: what the site shows once the card has started
CREATE TABLE IF NOT EXISTS locked_cards (
    event_id TEXT NOT NULL, kind TEXT NOT NULL,      -- 'picks' | 'bonuses'
    event_date TEXT, payload TEXT NOT NULL, made_at TEXT NOT NULL,
    PRIMARY KEY (event_id, kind)
);
-- MatchCast (next-opponent model): one row per fighter per day, written only when the prediction changed.
CREATE TABLE IF NOT EXISTS nextfight_log (
    fighter_id TEXT NOT NULL,
    made_at TEXT NOT NULL,           -- YYYY-MM-DD
    rank1_opponent_id TEXT,
    top5 TEXT,                       -- JSON [{"opponent_id", "p"}] (best first)
    p1 REAL,
    model_version TEXT,
    PRIMARY KEY (fighter_id, made_at)
);
-- MatchCast "called it": the #1 predicted opponent >= 60 days before the bout first appeared in scheduled_bouts.
CREATE TABLE IF NOT EXISTS nextfight_calls (
    fighter_id TEXT NOT NULL,
    opponent_id TEXT NOT NULL,
    predicted_at TEXT, announced_at TEXT NOT NULL, days_early INTEGER, rank INTEGER, p REAL,
    event_id TEXT, event_name TEXT, event_date TEXT, scored_at TEXT,
    PRIMARY KEY (fighter_id, opponent_id, announced_at)
);
CREATE TABLE IF NOT EXISTS event_article_state (
    event_id TEXT NOT NULL,
    horizon INTEGER NOT NULL,          -- days before the event (0 = current article, live)
    cutoff TEXT NOT NULL,              -- revision published strictly before this date
    title TEXT,
    revid INTEGER,                     -- NULL = no article existed yet
    rev_timestamp TEXT,
    main_f1 TEXT, main_f2 TEXT,        -- fighter ids of the main event stated in the article (if any)
    main_source TEXT,                  -- card | announced | background
    card_ids TEXT,                     -- JSON list of fighter ids on other announced bouts
    mentioned_ids TEXT,                -- JSON list of fighter ids linked anywhere in the article
    retrieved_at TEXT,
    PRIMARY KEY (event_id, horizon)
);

-- How a fighter entered the UFC (Dana White's Contender Series appearances, TUF tournament finals), with dates.
CREATE TABLE IF NOT EXISTS fighter_origins (
    fighter_id TEXT NOT NULL,
    origin TEXT NOT NULL,              -- dwcs | dwcs_winner | tuf_winner | tuf_finalist
    detail TEXT,
    date TEXT NOT NULL,
    PRIMARY KEY (fighter_id, origin, date)
);

-- Betting favourite per bout (ESPN, sources/espn_odds.py). Only who the favourite is and the no-vig implied
-- probability are kept (internal comparisons) - never sportsbook names, links, promotions or raw moneylines.
CREATE TABLE IF NOT EXISTS bout_favourites (
    espn_competition_id TEXT PRIMARY KEY,
    espn_event_id TEXT NOT NULL,
    event_id TEXT,                     -- our event (NULL while the ESPN event is not linked)
    bout_id TEXT,                      -- completed bout; NULL while upcoming / unmatched
    fighter1_id TEXT, fighter2_id TEXT,              -- in ESPN athlete order (fighter1_espn_id, fighter2_espn_id)
    fighter1_espn_id TEXT, fighter2_espn_id TEXT,
    favourite_espn_id TEXT,
    favourite_id TEXT,                 -- NULL = pick'em or favourite not mapped to our fighters
    p_favourite REAL,                  -- no-vig implied probability of the favourite (from decimal prices)
    source TEXT NOT NULL DEFAULT 'espn',
    fetched_at TEXT,
    is_final INTEGER NOT NULL DEFAULT 0,  -- 1 = frozen: last line before the start, or ESPN's archived pre-fight line
    capture TEXT                       -- pre_fight (captured before the start) | archive (read after the event)
);
CREATE INDEX IF NOT EXISTS ix_bout_fav_bout ON bout_favourites(bout_id);
CREATE INDEX IF NOT EXISTS ix_bout_fav_event ON bout_favourites(event_id);
CREATE TABLE IF NOT EXISTS bout_start_times (
    espn_competition_id TEXT PRIMARY KEY,
    espn_event_id TEXT NOT NULL,
    event_id TEXT,
    fighter1_id TEXT, fighter2_id TEXT,
    fighter1_espn_id TEXT, fighter2_espn_id TEXT,
    start_utc TEXT,                    -- YYYY-MM-DDTHH:MMZ: ESPN's start of the bout's card segment
    card_segment TEXT,                 -- main | prelims1 | prelims2 (NULL if ESPN gives none)
    match_number INTEGER               -- 1 = main event
);
CREATE INDEX IF NOT EXISTS ix_bout_start_event ON bout_start_times(event_id);
-- Total-rounds, method-of-victory and opening lines per bout (ESPN, sources/espn_odds.py), as no-vig probabilities
-- only: internal inputs of the fight-pick model, never shown or exported. Same capture / freeze rules as above.
CREATE TABLE IF NOT EXISTS bout_props (
    espn_competition_id TEXT PRIMARY KEY,
    espn_event_id TEXT NOT NULL,
    event_id TEXT, bout_id TEXT,
    fighter1_id TEXT, fighter2_id TEXT,              -- in ESPN athlete order (fighter1_espn_id, fighter2_espn_id)
    fighter1_espn_id TEXT, fighter2_espn_id TEXT,
    total_rounds REAL,                 -- over / under line in rounds (2.5 = halfway through round 3)
    p_over REAL,                       -- no-vig P(the bout lasts beyond total_rounds), mean over the books quoting it
    n_total_books INTEGER,
    p1_ko REAL, p1_sub REAL, p1_dec REAL, p2_ko REAL, p2_sub REAL, p2_dec REAL,  -- no-vig method of victory
    p1_open REAL, p1_close REAL,       -- no-vig P(fighter 1 wins) at the same book's opening and closing line
    fetched_at TEXT,
    is_final INTEGER NOT NULL DEFAULT 0,
    capture TEXT
);
CREATE INDEX IF NOT EXISTS ix_bout_props_bout ON bout_props(bout_id);
CREATE INDEX IF NOT EXISTS ix_bout_props_event ON bout_props(event_id);
-- MMA news headlines (sources/news.py): only the address slug and day of articles in the public sitemaps.
CREATE TABLE IF NOT EXISTS news_headlines (
    source TEXT NOT NULL, slug TEXT NOT NULL,
    published TEXT NOT NULL,           -- the sitemap's day when first seen (never before the publication)
    first_seen TEXT,
    PRIMARY KEY (source, slug)
);
-- Closing lines since 2013 (nlbair/ufc-data, CC BY 4.0, sources/odds_history.py): the no-vig probability only - an
-- internal input of the fight-pick model, never shown or exported.
CREATE TABLE IF NOT EXISTS closing_lines (
    bout_id TEXT PRIMARY KEY,
    fighter1_id TEXT NOT NULL,
    p_fighter1 REAL NOT NULL,          -- no-vig P(fighter1 wins) at the close
    source TEXT, retrieved_at TEXT
);
CREATE TABLE IF NOT EXISTS judge_rounds (         -- judges' round scores of decisions (nlbair/ufc-data, CC BY 4.0)
    bout_id TEXT NOT NULL, judge INTEGER NOT NULL, round INTEGER NOT NULL,
    fighter_id TEXT NOT NULL, opponent_id TEXT,
    margin REAL,                       -- fighter's round score minus the opponent's, before deductions
    PRIMARY KEY (bout_id, judge, round, fighter_id)
);
CREATE INDEX IF NOT EXISTS ix_judge_rounds_fighter ON judge_rounds(fighter_id);
CREATE TABLE IF NOT EXISTS fightmatrix_ranks (    -- FightMatrix pre-fight division rank per card and fighter (hidden input)
    fm_event_id TEXT NOT NULL, fm_fighter_id TEXT NOT NULL,
    event_id TEXT, bout_id TEXT, fighter_id TEXT,
    event_date TEXT, name TEXT, division TEXT,
    rank INTEGER,                      -- NULL = unranked
    unranked INTEGER,                  -- 1 when the card says [NR]
    elo_pre REAL, elo_mod_pre REAL, glicko_pre REAL,   -- FightMatrix's own ratings *before* this fight
    elo_post REAL, elo_mod_post REAL, glicko_post REAL,  -- ... after it (only ever used for a LATER bout)
    capture TEXT,                      -- event (completed card) | upcoming
    fetched_at TEXT,
    PRIMARY KEY (fm_event_id, fm_fighter_id)
);
CREATE INDEX IF NOT EXISTS ix_fightmatrix_ranks_bout ON fightmatrix_ranks(bout_id);
CREATE INDEX IF NOT EXISTS ix_fightmatrix_ranks_event ON fightmatrix_ranks(event_id);
CREATE TABLE IF NOT EXISTS fightmatrix_status (   -- completed cards already read
    fm_event_id TEXT PRIMARY KEY, event_date TEXT, event_id TEXT, n_fighters INTEGER, n_linked INTEGER,
    done_at TEXT, version TEXT
);
CREATE TABLE IF NOT EXISTS fighter_bases (        -- Wikipedia infobox "fighting out of", read as of a day before bouts
    fighter_id TEXT NOT NULL, as_of TEXT NOT NULL,   -- the read day (a bout day of the fighter)
    revid INTEGER, rev_ts TEXT,        -- the latest revision strictly before as_of (NULL: no article yet)
    base_raw TEXT,                     -- NULL when that revision had no such field
    team_raw TEXT,                     -- the infobox "team" (camp) of the same revision
    fetched_at TEXT,
    PRIMARY KEY (fighter_id, as_of)
);
CREATE TABLE IF NOT EXISTS nac_weighins (         -- Nevada commission results PDFs: weigh-in weight per contestant (hidden test input)
    pdf_url TEXT NOT NULL, bout_no INTEGER NOT NULL, side TEXT NOT NULL,
    event_id TEXT, event_date TEXT, bout_id TEXT, fighter_id TEXT,
    name TEXT, hometown TEXT,
    weight_lbs REAL,                   -- official weigh-in weight (the day before the fight)
    rounds INTEGER, referee TEXT,
    fetched_at TEXT,
    PRIMARY KEY (pdf_url, bout_no, side)
);
CREATE INDEX IF NOT EXISTS ix_nac_weighins_bout ON nac_weighins(bout_id);
CREATE TABLE IF NOT EXISTS nac_status (           -- results PDFs already read
    pdf_url TEXT PRIMARY KEY, event_date TEXT, event_id TEXT, n_bouts INTEGER, n_linked INTEGER, done_at TEXT,
    version TEXT
);
CREATE TABLE IF NOT EXISTS espn_odds_status (     -- historical backfill progress (one row per ESPN event)
    espn_event_id TEXT PRIMARY KEY,
    event_date TEXT, n_competitions INTEGER, n_lines INTEGER, done_at TEXT, version TEXT
);

CREATE TABLE IF NOT EXISTS data_issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    component TEXT,
    severity TEXT,                  -- info | warning | error
    code TEXT,
    message TEXT,
    details TEXT                    -- JSON
);

-- Prospective (live) prediction log, scored once the real main event is known.
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    event_id TEXT,
    event_name TEXT,
    event_date TEXT,
    days_ahead INTEGER,
    model_version TEXT,
    main_event_announced INTEGER,   -- was it already announced when predicted?
    top_pair TEXT,
    top_prob REAL,
    payload TEXT,                   -- JSON
    outcome_pair TEXT,
    outcome_rank INTEGER,
    outcome_prob REAL,
    scored_at TEXT
);

CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    kind TEXT,                      -- backtest | train
    model_version TEXT,
    status TEXT,
    config TEXT,
    summary TEXT,                   -- JSON
    artifact_path TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT,
    status TEXT,                    -- queued | running | succeeded | failed
    created_at TEXT,
    started_at TEXT,
    finished_at TEXT,
    progress REAL,
    message TEXT,
    error TEXT,
    traceback TEXT,
    log TEXT
);

-- Data collectors that only log for now (no model reads them yet). One row per collector run with its outcome.
CREATE TABLE IF NOT EXISTS collector_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collector TEXT NOT NULL,           -- youtube_views | hidden_benchmark
    started_at TEXT NOT NULL,
    status TEXT NOT NULL,              -- ok | robots_disallowed | offline | error
    n_rows INTEGER,
    message TEXT
);

-- Official UFC YouTube channel feed (sources/youtube_feed.py): one row per video per pipeline run (append-only).
CREATE TABLE IF NOT EXISTS youtube_video_stats (
    video_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    title TEXT,
    published TEXT,
    views INTEGER,
    likes INTEGER,                     -- media:starRating count; NULL when the feed has none
    PRIMARY KEY (video_id, fetched_at)
);
-- Entities a video title clearly names (redone offline every run); a column stays NULL when unsure.
CREATE TABLE IF NOT EXISTS youtube_video_links (
    video_id TEXT PRIMARY KEY,
    event_id TEXT,
    bout_id TEXT,                      -- completed bout (NULL for an upcoming bout: event_id + fighter_ids then)
    fighter_ids TEXT,                  -- JSON list of fighter ids, in title order
    method TEXT,
    linked_at TEXT
);

-- INTERNAL hidden benchmark (market_benchmark.py). Never exported to the site, never shown in the UI.
-- One row per market outcome ("Will X fight Y next?", "Will Y be <division> champion on <date>?").
CREATE TABLE IF NOT EXISTS polymarket_markets (
    market_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    event_slug TEXT,
    event_title TEXT,
    kind TEXT NOT NULL,                -- next_fight | division_champion | title_window
    subject_name TEXT,                 -- next_fight: the fighter whose next opponent is asked
    subject_fighter_id TEXT,           -- NULL unless confidently mapped
    division TEXT,                     -- division_champion: canonical division
    question TEXT,
    outcome_name TEXT,
    outcome_fighter_id TEXT,           -- NULL unless confidently mapped (always NULL for "Other")
    map_method TEXT,
    is_other INTEGER NOT NULL DEFAULT 0,
    end_date TEXT,
    first_seen_at TEXT,
    last_seen_at TEXT,
    closed INTEGER NOT NULL DEFAULT 0,
    resolved_yes INTEGER,              -- 1 / 0 once resolved, NULL before
    resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS polymarket_prices (     -- append-only snapshots of open outcomes
    market_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    price_yes REAL,
    best_bid REAL,
    best_ask REAL,
    last_trade REAL,
    PRIMARY KEY (market_id, fetched_at)
);
-- The model's probability for the same question on the same day (written by the track step).
CREATE TABLE IF NOT EXISTS benchmark_model_probs (
    market_id TEXT NOT NULL,
    made_on TEXT NOT NULL,             -- YYYY-MM-DD (UTC)
    model TEXT NOT NULL,               -- matchcast | crowncast
    p REAL,                            -- NULL when the model has no number for it (note says why)
    model_version TEXT,
    note TEXT,
    made_at TEXT,
    PRIMARY KEY (market_id, made_on, model)
);
"""

_init_lock = threading.Lock()
_initialised: set[str] = set()


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _connect_raw(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30, isolation_level=None)  # autocommit; explicit transactions
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(path: Path | None = None) -> Path:
    """Create tables if needed (idempotent)."""
    path = Path(path or get_settings().db_path)
    key = str(path)
    with _init_lock:
        conn = _connect_raw(path)
        try:
            conn.executescript(SCHEMA)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
        finally:
            conn.close()
        _initialised.add(key)
    return path


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or get_settings().db_path)
    if str(path) not in _initialised:
        init_db(path)
    return _connect_raw(path)


@contextmanager
def session(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Connection whose statements run in one transaction (rolled back on error)."""
    conn = connect(path)
    try:
        # IMMEDIATE takes the write lock up front (waiting up to busy_timeout). With a deferred BEGIN, a transaction
        # that reads first and writes later fails at once with "database is locked" (SQLITE_BUSY_SNAPSHOT) if another
        # connection (API thread, background job) committed in between - busy_timeout does not apply to that case.
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        conn.close()


@contextmanager
def reader(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
    finally:
        conn.close()


def upsert_many(
    conn: sqlite3.Connection,
    table: str,
    rows: Sequence[dict[str, Any]],
    conflict_cols: Sequence[str],
    update_cols: Iterable[str] | None = None,
) -> int:
    """INSERT ... ON CONFLICT DO UPDATE for a list of dicts sharing the same keys."""
    if not rows:
        return 0
    cols = list(rows[0].keys())
    if update_cols is None:
        update_cols = [c for c in cols if c not in conflict_cols]
    update_cols = list(update_cols)
    placeholders = ",".join("?" for _ in cols)
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) "
    if update_cols:
        sets = ",".join(f"{c}=excluded.{c}" for c in update_cols)
        sql += f"ON CONFLICT({','.join(conflict_cols)}) DO UPDATE SET {sets}"
    else:
        sql += f"ON CONFLICT({','.join(conflict_cols)}) DO NOTHING"
    conn.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])
    return len(rows)


def query(sql: str, params: Sequence[Any] | dict | None = None, path: Path | None = None) -> list[dict[str, Any]]:
    with reader(path) as conn:
        cur = conn.execute(sql, params or ())
        return [dict(r) for r in cur.fetchall()]


def read_df(sql: str, params: Sequence[Any] | dict | None = None, path: Path | None = None):
    import pandas as pd

    with reader(path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_meta(key: str, default: str | None = None, path: Path | None = None) -> str | None:
    rows = query("SELECT value FROM meta WHERE key=?", (key,), path)
    return rows[0]["value"] if rows else default


def set_meta(key: str, value: Any, path: Path | None = None) -> None:
    if not isinstance(value, str):
        value = json.dumps(value)
    with session(path) as conn:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


def record_issue(
    component: str,
    severity: str,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    path: Path | None = None,
) -> None:
    """Persist a data-quality issue (missing / incomplete / suspicious data)."""
    try:
        with session(path) as conn:
            conn.execute(
                "INSERT INTO data_issues(created_at, component, severity, code, message, details) VALUES (?,?,?,?,?,?)",
                (utcnow_iso(), component, severity, code, message, json.dumps(details or {}, default=str)),
            )
    except sqlite3.Error:  # never let issue-recording crash the caller
        pass


def clear_issues(component: str, path: Path | None = None) -> None:
    with session(path) as conn:
        conn.execute("DELETE FROM data_issues WHERE component=?", (component,))


def table_counts(path: Path | None = None) -> dict[str, int]:
    tables = [
        "events", "fighters", "bouts", "bout_stats", "rankings_snapshots", "ranking_entries",
        "pageviews", "wiki_titles", "nationality_evidence", "scheduled_bouts", "predictions", "data_issues",
    ]
    out = {}
    with reader(path) as conn:
        for t in tables:
            out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    return out
