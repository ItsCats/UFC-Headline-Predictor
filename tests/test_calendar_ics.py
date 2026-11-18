from datetime import datetime, timezone

from ufcpredictor import calendar_ics as C

NOW = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)


def _ev(slug="ufc-335", start=None, hypothetical=False):
    bout = {"is_main_event": True, "fighter1": {"name": "Charles Oliveira"}, "fighter2": {"name": "Diego Lopes"},
            "pick": {"winner": "Charles Oliveira", "p_win": 0.62}}
    return {"slug": slug, "name": "UFC 335: Oliveira vs. Lopes", "date": "2026-12-05", "hypothetical": hypothetical,
            "location": "Las Vegas, Nevada, United States", "page_data": {"start": start}, "fight_data": [{"bout": bout}]}


def _unfold(s: str) -> str:
    return s.replace("\r\n ", "")


def test_timed_event_and_escaping():
    ev = _ev(start={"first_bout_utc": "2026-12-05T23:00Z", "main_card_utc": "2026-12-06T03:00Z"})
    ics = C.calendar([ev], "x", NOW)
    assert ics.startswith("BEGIN:VCALENDAR\r\n") and ics.endswith("END:VCALENDAR\r\n")
    u = _unfold(ics)
    assert "DTSTART:20261205T230000Z" in u and "DTEND:20261206T060000Z" in u
    assert "LOCATION:Las Vegas\\, Nevada\\, United States" in u
    assert "Model pick: Charles Oliveira (62%)" in u and "UID:ufc-335@" in u
    assert "odds" not in u.lower().replace("not betting advice", "")
    assert all(len(line.encode()) <= 75 for line in ics.split("\r\n"))


def test_all_day_until_start_times_known():
    u = _unfold(C.calendar([_ev()], "x", NOW))
    assert "DTSTART;VALUE=DATE:20261205" in u and "DTEND;VALUE=DATE:20261206" in u
    assert "dates=20261205%2F20261206" in C.google_event_link(_ev())


def test_fold_never_splits_utf8():
    line = "DESCRIPTION:" + "é" * 80
    folded = C._fold(line)
    assert all(len(p.encode()) <= 75 for p in folded.split("\r\n"))
    assert folded.replace("\r\n ", "") == line


def test_write_feed_and_page_data(tmp_path):
    evs = [_ev(), _ev("ufc-fight-night-2026-12-12"), _ev("ufc-336", hypothetical=True)]
    res = C.write(tmp_path, evs, NOW)
    assert res["events"] == 2
    feed = (tmp_path / "calendar" / "ufc-schedule.ics").read_text()
    assert feed.count("BEGIN:VEVENT") == 2
    assert (tmp_path / "calendar" / "ufc-335.ics").exists()
    assert not (tmp_path / "calendar" / "ufc-336.ics").exists()
    assert evs[0]["page_data"]["calendar"]["ics"] == "/calendar/ufc-335.ics"
    links = C.feed_links()
    assert links["webcal"].startswith("webcal://") and "cid=webcal%3A%2F%2F" in links["google"]
