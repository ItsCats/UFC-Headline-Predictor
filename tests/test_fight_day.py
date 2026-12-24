"""Fight-day refreshes: when the site is rebuilt around a card, the wait-and-dispatch loop, the public plan file, the
shorter cache times of a refresh run and the two workflows that use them. No network."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from ufcpredictor import db
from ufcpredictor import fight_day as FD
from ufcpredictor.http import FetchResult

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def card(day, first=None, main=None, name="UFC 999"):
    return {"event": name, "date": day, "first_bout_utc": first, "main_card_utc": main}


# real start times (ESPN): a normal Fight Night, a five-hour pay-per-view evening, the one-segment White House card, a
# card that starts at midnight UTC and a Sunday card in Australia that starts on Saturday UTC
FIGHT_NIGHT = card("2026-11-07", "2026-11-07T22:00Z", "2026-11-08T01:00Z")
NUMBERED = card("2026-12-12", "2026-12-12T22:00Z", "2026-12-13T02:00Z")
ONE_SEGMENT = card("2026-06-14", "2026-06-15T00:00Z", "2026-06-15T00:00Z")
AUSTRALIA = card("2027-02-07", "2027-02-06T19:00Z", "2027-02-06T22:00Z")
WEDNESDAY = card("2027-01-13", "2027-01-13T22:00Z", "2027-01-14T01:00Z")      # no hourly schedule on these days


def times(c):
    return [r.at.strftime("%m-%dT%H:%M") for r in FD.planned([c])]


# --------------------------------------------------------------------------- the plan
def test_normal_card_three_refreshes_before_and_three_after():
    assert times(FIGHT_NIGHT) == ["11-07T17:00", "11-07T20:00", "11-07T21:10", "11-08T00:30", "11-08T03:00", "11-08T05:00"]


def test_results_refreshes_follow_the_length_of_the_card():
    before, results = times(NUMBERED)[:3], times(NUMBERED)[3:]
    assert before == ["12-12T17:00", "12-12T20:00", "12-12T21:10"]
    assert results[-1] == "12-13T06:00"                        # an hour longer than a normal card: 8 h, not 7 h
    assert "12-13T00:30" < results[0] < results[1] < results[-1]
    assert times(ONE_SEGMENT)[-1] == "06-15T04:00"             # seven bouts, all listed at one time: done early


def test_unknown_start_time_uses_the_usual_us_start():
    assert times(card("2026-11-07")) == times(FIGHT_NIGHT)
    assert times(card("2026-11-07", "2026-11-07T22:00Z", None)) == times(FIGHT_NIGHT)
    # a main card listed before the first bout or a day later is an error in the source, not a card length
    for wrong in ("2026-11-07T20:00Z", "2026-11-09T01:00Z"):
        assert times(card("2026-11-07", "2026-11-07T22:00Z", wrong)) == times(FIGHT_NIGHT)


def test_unusable_cards_are_skipped():
    assert FD.planned([card(None), card("soon"), {}, None, "x"]) == []


def test_last_refresh_before_a_card_runs_before_its_date_ends_in_utc():
    """From midnight UTC on the pipeline no longer lists the card as upcoming, so its picks could not be made again."""
    late = card("2026-11-07", "2026-11-08T01:00Z", "2026-11-08T04:00Z")
    before = [r for r in FD.planned([late]) if r.at < utc("2026-11-08T01:00Z")]
    assert [r.at for r in before] == [utc("2026-11-07T20:00Z"), utc("2026-11-07T23:00Z"), utc("2026-11-07T23:30Z")]


def test_overseas_card_goes_by_its_start_time_not_its_date():
    assert times(AUSTRALIA) == ["02-06T14:00", "02-06T17:00", "02-06T18:10", "02-06T21:30", "02-07T00:00", "02-07T02:00"]


def test_refreshes_that_fall_together_are_merged():
    same_day = card("2026-11-07", "2026-11-07T22:10Z", "2026-11-08T01:10Z", name="Other")
    assert len(FD.planned([FIGHT_NIGHT, same_day])) == 6
    at = [r.at for r in FD.planned([FIGHT_NIGHT, same_day])]
    assert min(b - a for a, b in zip(at, at[1:])) >= FD.MIN_GAP


def test_due_skips_past_ones_and_stops_at_the_budget():
    cards = [FIGHT_NIGHT]
    assert [r.at.hour for r in FD.due(cards, utc("2026-11-07T15:30Z"))] == [17, 20]          # 21:10 is 5 h 40 min away
    assert [r.at.hour for r in FD.due(cards, utc("2026-11-07T18:00Z"))] == [20, 21]
    assert FD.due(cards, utc("2026-11-07T11:00Z")) == []                                     # first one 6 h away
    assert [r.at.hour for r in FD.due(cards, utc("2026-11-07T11:00Z"), timedelta(hours=7))] == [17]
    assert FD.due(cards, utc("2026-11-08T05:00Z")) == []           # the job that sent it must not find it again
    assert FD.due([], utc("2026-11-07T15:30Z")) == []


# --------------------------------------------------------------------------- the loop
class Clock:
    def __init__(self, start: str):
        self.t = utc(start)

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.t += timedelta(seconds=seconds)


def test_wait_and_dispatch_sends_each_refresh_at_its_time():
    clock, sent = Clock("2026-11-07T18:00Z"), []
    todo = FD.due([FIGHT_NIGHT], clock.now())
    assert FD.wait_and_dispatch(todo, lambda: sent.append(clock.now()) or True, clock.now, clock.sleep) == 0
    assert sent == [utc("2026-11-07T20:00Z"), utc("2026-11-07T21:10Z")]


def test_failed_dispatch_is_retried_then_counted_and_the_rest_still_runs():
    clock, answers, sent = Clock("2026-11-07T18:00Z"), [False, True] + [False] * FD.ATTEMPTS, []
    todo = FD.due([FIGHT_NIGHT], clock.now())
    assert FD.wait_and_dispatch(todo, lambda: sent.append(clock.now()) or answers.pop(0), clock.now, clock.sleep) == 1
    assert len(sent) == 2 + FD.ATTEMPTS and answers == []


def test_next_start_only_for_refreshes_the_schedule_does_not_reach():
    begin = utc("2027-01-12T12:00Z")                                      # Tuesday; the first refresh is on Wednesday 17:00
    assert FD.next_start([WEDNESDAY], begin, begin) == begin + FD.BUDGET
    assert FD.next_start([WEDNESDAY], utc("2027-01-12T04:59Z"), utc("2027-01-12T04:59Z")) is None       # over 36 h away
    friday = utc("2026-11-06T12:00Z")
    assert FD.next_start([FIGHT_NIGHT], friday, friday) is None           # Saturday: the hourly schedule reaches it
    over = utc("2027-01-14T05:00Z")
    assert FD.next_start([WEDNESDAY], over, over) is None                 # nothing left
    # a refresh just after the end of the wait: the next job starts early enough to be there in time
    close = utc("2027-01-13T17:00Z") - FD.BUDGET - timedelta(seconds=10)
    assert FD.next_start([WEDNESDAY], close, close) == utc("2027-01-13T17:00Z") - FD.HANDOVER
    # after its last refresh a job starts the next one, never in the past
    sent = utc("2027-01-13T21:10Z")
    assert FD.next_start([WEDNESDAY], utc("2027-01-13T15:55:30Z"), sent) == sent + timedelta(seconds=30)
    assert FD.next_start([WEDNESDAY], utc("2027-01-13T10:00Z"), sent) == sent


def test_the_schedule_covers_a_refresh_only_if_a_job_can_start_from_friday_to_sunday():
    def covered(t):
        return FD.covered(FD.Refresh(utc(t), ""))

    assert covered("2027-01-16T17:00Z") and covered("2027-01-17T05:00Z") and covered("2027-01-17T23:59Z")      # Sat, Sun
    assert covered("2027-01-15T06:00Z") and not covered("2027-01-15T04:00Z")       # Friday: its lead-up starts on Thursday
    assert not covered("2027-01-13T17:00Z") and not covered("2027-01-18T01:00Z")   # Wednesday, Monday


def simulate(cards, start: str, ticks: bool = False, pipeline_ok: bool = True):
    """Both workflows with GitHub's concurrency rule (one job runs, one waits, a newer request replaces the waiting
    one). Returns the refreshes sent and the (begin, end) of every fight-day job."""
    pipeline_takes, startup, handover = timedelta(minutes=12), timedelta(seconds=20), timedelta(hours=36)
    requests, sent, jobs, free_at = [utc(start)], [], [], utc(start)
    if ticks:       # every hour from Friday to Sunday, each 7.6 hours late
        day0 = utc(start).replace(hour=0, minute=23) - timedelta(days=1)
        hours = [day0 + timedelta(hours=h) for h in range(5 * 24)]
        requests += [t + timedelta(hours=7.6) for t in hours if t.weekday() in FD.TICK_DAYS and t + timedelta(hours=7.6) > utc(start)]
    while requests:
        requests.sort()
        begin = now = max(requests.pop(0), free_at) + startup
        requests = [r for r in requests if r > begin]      # those that came while it waited were replaced by it
        for r in FD.due(cards, begin):
            now = r.at
            sent.append(r.at)
            done = r.at + pipeline_takes
            if pipeline_ok and FD.due(cards, done, handover):       # last step of update-and-deploy.yml
                requests.append(done)
        again = FD.next_start(cards, begin, now)                    # the job starts its own successor
        if again:
            now = again
            requests.append(again)
        free_at = now
        jobs.append((begin, now))
        assert len(jobs) < 200, "the two workflows keep starting each other"
    return sent, jobs


@pytest.mark.parametrize("ticks", [True, False])
@pytest.mark.parametrize("c,start", [(FIGHT_NIGHT, "2026-11-07T12:30Z"), (NUMBERED, "2026-12-12T12:30Z"),
                                     (ONE_SEGMENT, "2026-06-14T14:30Z"), (AUSTRALIA, "2027-02-06T09:30Z"),
                                     (WEDNESDAY, "2027-01-12T14:00Z")])
def test_the_two_workflows_send_every_refresh_once_and_then_stop(c, start, ticks):
    sent, jobs = simulate([c], start, ticks)
    assert sent == [r.at for r in FD.planned([c])]          # each one once; with and without the hourly schedule
    assert ticks or len(jobs) <= 16


@pytest.mark.parametrize("pipeline_ok", [True, False])
def test_weekday_card_keeps_one_job_waiting_from_36_hours_before(pipeline_ok):
    """From any start in the 36 hours before the first refresh, also when the refresh runs themselves fail."""
    want = [r.at for r in FD.planned([WEDNESDAY])]
    t = want[0] - timedelta(hours=36)
    while t < want[0] - timedelta(minutes=5):
        sent, jobs = simulate([WEDNESDAY], t.isoformat(), pipeline_ok=pipeline_ok)
        assert sent == want, t
        assert len(jobs) <= 16 and jobs[-1][1] <= want[-1] + timedelta(minutes=13), t       # it ends with the card
        assert all(b - a <= FD.BUDGET for a, b in jobs), t
        t += timedelta(minutes=7, seconds=13)


@pytest.mark.parametrize("c,start", [(FIGHT_NIGHT, "2026-11-06T12:00Z"), (NUMBERED, "2026-12-11T06:00Z"),
                                     (AUSTRALIA, "2027-02-05T06:00Z")])
def test_no_idle_jobs_for_weekend_cards(c, start):
    assert [b - a for a, b in simulate([c], start)[1]] == [timedelta(0)]         # one early start: it ends at once
    sent, jobs = simulate([c], start, ticks=True)
    planned = [r.at for r in FD.planned([c])]
    assert sent == planned
    assert all(a >= planned[0] - FD.BUDGET for a, b in jobs if b > a)            # nobody waits before the last 5 h 15 min


# --------------------------------------------------------------------------- command line
def _file(tmp_path, *cards):
    p = tmp_path / "fight_day.json"
    p.write_text(json.dumps({"cards": list(cards)}), encoding="utf-8")
    return str(p)


def test_cli_prints_the_plan_and_answers_check(tmp_path, monkeypatch, capsys):
    f = _file(tmp_path, FIGHT_NIGHT)
    monkeypatch.setattr(FD, "_now", lambda: utc("2026-11-06T20:00Z"))
    assert FD.main([f]) == 0
    assert "2026-11-07 17:00 UTC" in capsys.readouterr().out
    assert FD.main([f, "--check"]) == FD.NOTHING_DUE                                   # 21 hours away
    assert FD.main([f, "--check", "--budget-minutes", str(36 * 60)]) == 0
    monkeypatch.setattr(FD, "_now", lambda: utc("2026-11-09T00:00Z"))
    assert FD.main([f, "--check", "--budget-minutes", str(36 * 60)]) == FD.NOTHING_DUE     # the card is over


def test_cli_runs_the_given_command_at_each_time(tmp_path, monkeypatch):
    clock, log = Clock("2026-11-07T18:00Z"), tmp_path / "log.txt"
    monkeypatch.setattr(FD, "_now", clock.now)
    monkeypatch.setattr(FD, "_sleep", clock.sleep)
    f = _file(tmp_path, FIGHT_NIGHT)
    write = f"{sys.executable} -c \"open('{log}', 'a').write('%s ')\""
    assert FD.main([f, "--run", write % "refresh", "--again", write % "again"]) == 0
    assert log.read_text() == "refresh refresh "            # Saturday: the hourly schedule starts the next job
    clock.t = utc("2026-11-07T18:00Z")
    assert FD.main([f, "--run", f"{sys.executable} -c 'raise SystemExit(4)'"]) == 1


def test_cli_starts_itself_again_for_a_weekday_card(tmp_path, monkeypatch):
    clock, log = Clock("2027-01-12T20:00Z"), tmp_path / "log.txt"
    monkeypatch.setattr(FD, "_now", clock.now)
    monkeypatch.setattr(FD, "_sleep", clock.sleep)
    f = _file(tmp_path, WEDNESDAY)
    write = f"{sys.executable} -c \"open('{log}', 'a').write('%s ')\""
    assert FD.main([f, "--run", write % "refresh", "--again", write % "again"]) == 0
    assert log.read_text() == "again " and clock.t == utc("2027-01-13T01:15Z")       # it waited out its 5 h 15 min
    assert FD.main([f, "--run", write % "refresh", "--again", f"{sys.executable} -c 'raise SystemExit(4)'"]) == 1
    clock.t = utc("2027-01-12T20:00Z")
    assert FD.main([f, "--run", write % "refresh"]) == 0 and clock.t == utc("2027-01-12T20:00Z")       # without --again


def test_cli_needs_only_the_standard_library(tmp_path):
    """The workflow runs it on the runner's own Python, without installing anything."""
    r = subprocess.run([sys.executable, "-S", "-m", "ufcpredictor.fight_day", _file(tmp_path, FIGHT_NIGHT)],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- the public file
def test_export_payload_lists_cards_from_yesterday_to_ten_days_ahead(tmp_db):
    from ufcpredictor.export import fight_day_payload

    today = date(2026, 12, 12)
    with db.session() as conn:
        for eid, days, status in (("old", -2, "completed"), ("yest", -1, "completed"), ("now", 0, "scheduled"),
                                  ("off", 1, "cancelled"), ("soon", 10, "scheduled"), ("far", 11, "scheduled")):
            conn.execute("INSERT INTO events(event_id, name, date, status) VALUES (?,?,?,?)",
                         (eid, f"UFC {eid}", (today + timedelta(days=days)).isoformat(), status))
        for cid, start, seg, n in (("c1", "2026-12-13T02:00Z", "main", 1), ("c2", "2026-12-12T22:00Z", "prelims2", 9)):
            conn.execute("INSERT INTO bout_start_times(espn_competition_id, espn_event_id, event_id, start_utc, "
                         "card_segment, match_number) VALUES (?,'900','now',?,?,?)", (cid, start, seg, n))
        conn.execute("INSERT INTO bout_favourites(espn_competition_id, espn_event_id, event_id, p_favourite, source, "
                     "fetched_at) VALUES ('c1','900','now',0.7123,'espn','x')")
    out = fight_day_payload(today)
    assert out["cards"] == [
        {"event": "UFC yest", "date": "2026-12-11", "first_bout_utc": None, "main_card_utc": None},
        {"event": "UFC now", "date": "2026-12-12", "first_bout_utc": "2026-12-12T22:00Z", "main_card_utc": "2026-12-13T02:00Z"},
        {"event": "UFC soon", "date": "2026-12-22", "first_bout_utc": None, "main_card_utc": None}]
    assert set(out) == {"generated_at", "cards"}                 # nothing else: no favourite, no line, no source
    assert len(FD.planned(out["cards"])) == 18


# --------------------------------------------------------------------------- fresh pages in a refresh run
def test_page_ttl_is_short_only_in_refresh_runs_and_near_the_card(monkeypatch):
    now, hours6 = utc("2026-12-12T20:00Z"), 6 * 3600.0
    monkeypatch.delenv("UFCP_REFRESH", raising=False)
    assert FD.page_ttl(hours6, "2026-12-12", now) == hours6
    monkeypatch.setenv("UFCP_REFRESH", "")                        # what the workflow sets in a daily run
    assert FD.page_ttl(hours6, "2026-12-12", now) == hours6
    monkeypatch.setenv("UFCP_REFRESH", "1")
    assert FD.page_ttl(hours6, "2026-12-12", now) == FD.page_ttl(hours6) == FD.REFRESH_TTL <= 900
    assert FD.page_ttl(hours6, "2026-12-14", now) == FD.REFRESH_TTL
    assert FD.page_ttl(hours6, "2026-12-15", now) == hours6
    assert FD.page_ttl(60.0, "2026-12-12", now) == 60.0           # never longer than usual


class RecordingHttp:
    """Answers every URL from ``routes`` (default ``{}``) and records the cache time asked for."""

    def __init__(self, routes=None):
        self.routes, self.ttl = routes or {}, {}

    def get(self, url, params=None, **kw):
        self.ttl[(url, (params or {}).get("dates"))] = kw.get("cache_ttl")
        return FetchResult(url=url, status=200, content=json.dumps(self.routes.get(url, {})).encode(), headers={},
                           fetched_at="2026-12-12T20:00:00Z")


@pytest.mark.parametrize("refresh", [True, False])
def test_lines_of_near_cards_are_read_again_in_refresh_runs(tmp_db, monkeypatch, refresh):
    from ufcpredictor.sources import espn_odds as O

    monkeypatch.setenv("UFCP_REFRESH", "1" if refresh else "")
    with db.session() as conn:
        for espn_id, d in (("900", "2026-12-12"), ("901", "2027-01-16")):
            conn.execute("INSERT INTO events(event_id, name, date, status, espn_id) VALUES (?,?,?,'scheduled',?)",
                         (f"espn:{espn_id}", f"UFC {espn_id}", d, espn_id))
    near, far = (O.CORE_EVENT_URL.format(event_id=e) for e in ("900", "901"))
    routes = {u: {"competitions": [{"id": "c1", "date": start, "matchNumber": 1, "odds": {"$ref": "x"},
                                    "competitors": [{"id": "1", "order": 1}, {"id": "2", "order": 2}]}]}
              for u, start in ((near, "2026-12-13T02:00Z"), (far, "2027-01-17T02:00Z"))}
    http = RecordingHttp(routes)
    O.update_upcoming(http=http, now=utc("2026-12-12T20:00Z"))
    short = FD.REFRESH_TTL if refresh else O.UPCOMING_TTL
    odds = [O.ODDS_URL.format(event_id=e, competition_id="c1") for e in ("900", "901")]
    assert http.ttl[(near, None)] == http.ttl[(odds[0], None)] == short
    assert http.ttl[(far, None)] == http.ttl[(odds[1], None)] == O.UPCOMING_TTL


@pytest.mark.parametrize("refresh", [True, False])
def test_espn_card_pages_are_read_again_in_refresh_runs(tmp_db, monkeypatch, refresh):
    from ufcpredictor.sources import espn as E

    monkeypatch.setenv("UFCP_REFRESH", "1" if refresh else "")
    today = datetime.now(timezone.utc).date()

    def event(eid, days):
        return {"id": eid, "name": f"UFC {eid}: A vs. B", "date": f"{(today + timedelta(days=days)).isoformat()}T22:00Z",
                "status": {"type": {"state": "pre"}},
                "competitions": [{"id": f"c{eid}", "date": f"{(today + timedelta(days=days)).isoformat()}T22:00Z",
                                  "status": {"type": {"state": "pre"}},
                                  "competitors": [{"id": str(k), "order": k, "athlete": {"displayName": f"Fighter {eid}{k}"}}
                                                  for k in (1, 2)]}]}

    http = RecordingHttp({E.SCOREBOARD_URL: {"leagues": [{}], "events": [event("900", 1), event("901", 30)]}})
    short = FD.REFRESH_TTL if refresh else E.SIX_HOURS
    assert len(E.upcoming_events(today.isoformat(), http=http)) == 2
    this_year = f"{today - timedelta(days=1):%Y%m%d}-{today.year}1231"
    assert http.ttl[(E.SCOREBOARD_URL, this_year)] == short
    assert http.ttl[(E.FIGHTCENTER_URL.format(event_id="900"), None)] == short
    assert http.ttl[(E.FIGHTCENTER_URL.format(event_id="901"), None)] == E.SIX_HOURS
    http.ttl.clear()
    E.event_card("900", event("900", 1)["date"], http=http, enrich=False)
    assert set(http.ttl.values()) == {short}


@pytest.mark.parametrize("refresh", [True, False])
def test_wikipedia_event_articles_are_read_again_in_refresh_runs(tmp_db, monkeypatch, refresh):
    from ufcpredictor import fight_week as FW
    from ufcpredictor.sources import wikipedia as W

    monkeypatch.setenv("UFCP_REFRESH", "1" if refresh else "")
    asked = []

    class Client(W.WikipediaClient):
        def __init__(self):
            pass

        def _api(self, params, cache_ttl=None):
            asked.append(cache_ttl)
            return {"query": {"pages": [{"title": params["titles"], "revisions": [
                {"revid": 1, "slots": {"main": {"content": "x"}}}]}]}}

    short = FD.REFRESH_TTL if refresh else W.CURRENT_TTL
    Client().current_wikitext("UFC 999")
    FW._fetch(Client(), ["UFC 999"], 3 * 3600)
    FW._fetch(Client(), ["UFC 1"], 30 * 24 * 3600)              # articles of old cards keep their month
    assert asked == [short, short, 30 * 24 * 3600]


# --------------------------------------------------------------------------- the workflows
def _workflow(name):
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return wf, wf[True], next(iter(wf["jobs"].values()))        # YAML 1.1 reads the key "on" as true


def _step(job, word):
    return next(s for s in job["steps"] if word in s.get("name", ""))


def test_update_workflow_refresh_input_replaces_the_weekend_schedules():
    wf, on, job = _workflow("update-and-deploy.yml")
    assert [c["cron"] for c in on["schedule"]] == ["17 10 * * *"]
    assert on["workflow_dispatch"]["inputs"]["refresh"] == {
        "description": on["workflow_dispatch"]["inputs"]["refresh"]["description"], "type": "boolean", "default": False}
    assert wf["permissions"] == {"contents": "write", "actions": "write"}
    assert job["env"]["REFRESH"] == "${{ inputs.refresh && '1' || '0' }}"
    assert job["env"]["UFCP_REFRESH"] == "${{ inputs.refresh && '1' || '' }}"
    timer, deploy = _step(job, "Fight day - start"), _step(job, "Deploy to Netlify")
    assert "fight-day.yml/dispatches" in timer["run"] and "site/data/fight_day.json" in timer["run"]
    assert timer["if"] == deploy["if"] and job["steps"].index(timer) > job["steps"].index(deploy)


def test_a_failed_model_turns_the_update_run_red_after_everything_else():
    """The site deploys without the model, so nothing showed that fight-pick training failed for ten days."""
    _, _, job = _workflow("update-and-deploy.yml")
    flag = 'echo "TRAIN_FAILED=1" >> "$GITHUB_ENV"'
    for word, command in (("Fight picks", "ufcpredictor picks"), ("MatchCast", "ufcpredictor matchcast"),
                          ("BonusCast", "ufcpredictor bonuscast")):
        run = _step(job, word)["run"]
        lines = [x for x in run.splitlines() if command in x]
        assert len(lines) == 2 and all(flag in x for x in lines)
    last = job["steps"][-1]
    assert last["if"] == "env.TRAIN_FAILED == '1'" and last["run"].rstrip().endswith("exit 1")


def test_fight_day_workflow_waits_and_dispatches_the_refresh():
    wf, on, job = _workflow("fight-day.yml")
    minute, *rest = on["schedule"][0]["cron"].split()
    assert rest == ["*", "*", "*", "5,6,0"] and int(minute) % 5
    assert {(int(d) - 1) % 7 for d in rest[-1].split(",")} == set(FD.TICK_DAYS)      # cron counts from Sunday = 0
    assert "workflow_dispatch" in on
    assert wf["permissions"] == {"actions": "write", "contents": "read"}
    assert wf["concurrency"] == {"group": "fight-day", "cancel-in-progress": False}
    assert FD.BUDGET + timedelta(minutes=15) <= timedelta(minutes=job["timeout-minutes"]) < timedelta(hours=6)
    run = job["steps"][-1]["run"]
    assert "https://mmapredictor.net/data/fight_day.json" in run and "inputs[refresh]=true" in run
    assert "update-and-deploy.yml/dispatches" in run and "pip install" not in str(job)
    assert "--again" in run and "fight-day.yml/dispatches" in run


@pytest.mark.parametrize("name", ["update-and-deploy.yml", "fight-day.yml"])
def test_workflow_shell_scripts_are_valid(name):
    _, _, job = _workflow(name)
    for s in job["steps"]:
        if "run" in s:
            script = re.sub(r"\$\{\{.*?\}\}", "x", s["run"])
            r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
            assert r.returncode == 0, f"{s.get('name')}: {r.stderr}"


@pytest.mark.parametrize("days,on", [(-2, "0"), (-1, "1"), (0, "1"), (1, "1"), (2, "0")])
def test_refresh_run_finds_the_card_from_yesterday_to_tomorrow(tmp_path, days, on):
    """A Sunday card in Australia starts on Saturday UTC: its refreshes run while its date is still tomorrow."""
    _, _, job = _workflow("update-and-deploy.yml")
    code = re.search(r"<<'EOF'\n(.*?)\nEOF", _step(job, "is a card")["run"], re.S).group(1)
    (tmp_path / "data").mkdir()
    con = sqlite3.connect(tmp_path / "data" / "ufc.sqlite3")
    con.execute("CREATE TABLE events(date TEXT)")
    con.execute("INSERT INTO events VALUES (?)", ((datetime.now(timezone.utc).date() + timedelta(days=days)).isoformat(),))
    con.commit()
    con.close()
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "TZ": "UTC"})
    assert r.stdout.strip() == f"FIGHT_NIGHT={on}", r.stderr
