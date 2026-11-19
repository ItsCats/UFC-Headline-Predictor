"""Synthetic but internally consistent UFC-like data for offline tests."""
from __future__ import annotations

import random
from datetime import date, timedelta

from ufcpredictor import db
from ufcpredictor.ingest.normalize import normalize_name

DIVS = ["Lightweight", "Welterweight", "Middleweight"]
COUNTRIES = ["United States", "Brazil", "Russia", "United Kingdom"]


def make_world(n_events: int = 60, fighters_per_div: int = 14, seed: int = 3, start: date = date(2015, 1, 3)) -> dict:
    """Insert events/fighters/bouts/stats into the configured (temporary) DB. Returns ids for assertions."""
    rnd = random.Random(seed)
    db.init_db()
    fighters = []
    for d in DIVS:
        for i in range(fighters_per_div):
            fid = f"{d[:2].lower()}{i:02d}"
            fighters.append({"fighter_id": fid, "name": f"{d} Fighter {i}", "name_norm": normalize_name(f"{d} Fighter {i}"),
                             "dob": f"{1985 + i % 10}-0{1 + i % 9}-15", "weight_lbs": {"Lightweight": 155, "Welterweight": 170, "Middleweight": 185}[d],
                             "nationality": COUNTRIES[i % 4], "division": d, "skill": rnd.gauss(0, 1)})
    events, bouts, stats = [], [], []
    champs = {d: f"{d[:2].lower()}00" for d in DIVS}
    for e in range(n_events):
        d0 = start + timedelta(days=14 * e)
        eid = f"ev{e:03d}"
        etype = "numbered" if e % 3 == 0 else "fight_night"
        name = f"UFC {100 + e}" if etype == "numbered" else f"UFC Fight Night {200 + e}"
        country = COUNTRIES[e % 4]
        events.append({"event_id": eid, "name": name, "date": d0.isoformat(), "country": country, "event_type": etype,
                       "event_number": 100 + e if etype == "numbered" else None, "status": "completed", "source": "test"})
        used = set()
        order = 0
        # main event: title fight on numbered events
        div = DIVS[e % 3]
        pool = [f for f in fighters if f["division"] == div]
        if etype == "numbered":
            champ = champs[div]
            opp = rnd.choice([f["fighter_id"] for f in pool if f["fighter_id"] != champ][:5])
            pairs = [(champ, opp, True)]
        else:
            a, b = rnd.sample([f["fighter_id"] for f in pool], 2)
            pairs = [(a, b, False)]
        for d in DIVS:
            pl = [f["fighter_id"] for f in fighters if f["division"] == d]
            rnd.shuffle(pl)
            for k in range(0, 6, 2):
                pairs.append((pl[k], pl[k + 1], False))
        for a, b, title in pairs:
            if a in used or b in used:
                continue
            used |= {a, b}
            sa = next(f["skill"] for f in fighters if f["fighter_id"] == a)
            sb = next(f["skill"] for f in fighters if f["fighter_id"] == b)
            win = a if rnd.random() < 1 / (1 + 10 ** ((sb - sa) / 2)) else b
            method = rnd.choice(["KO/TKO", "SUB", "DEC_U", "DEC_S"])
            rnd_ = 3 if method.startswith("DEC") else rnd.randint(1, 3)
            bid = f"{eid}b{order}"
            wc = next(f["division"] for f in fighters if f["fighter_id"] == a)
            bouts.append({"bout_id": bid, "event_id": eid, "bout_order": order, "is_main_event": int(order == 0),
                          "fighter1_id": a, "fighter2_id": b, "fighter1_name": next(f["name"] for f in fighters if f["fighter_id"] == a),
                          "fighter2_name": next(f["name"] for f in fighters if f["fighter_id"] == b), "winner_id": win,
                          "result": "win", "method": method, "round": rnd_, "time_sec": 180, "total_time_sec": (rnd_ - 1) * 300 + 180,
                          "scheduled_rounds": 5 if order == 0 else 3, "weight_class": wc, "is_title_bout": int(title),
                          "is_interim_title": 0, "is_womens": 0, "source": "test"})
            if title:
                champs[wc] = win
            for f in (a, b):
                stats.append({"bout_id": bid, "fighter_id": f, "kd": rnd.randint(0, 1), "sig_landed": rnd.randint(10, 80),
                              "sig_attempted": 120, "total_landed": 90, "total_attempted": 150, "td_landed": rnd.randint(0, 3),
                              "td_attempted": 5, "sub_att": rnd.randint(0, 2), "rev": 0, "ctrl_sec": 60})
            order += 1
    with db.session() as conn:
        db.upsert_many(conn, "events", events, ["event_id"])
        db.upsert_many(conn, "fighters", [{k: v for k, v in f.items() if k not in ("division", "skill")} for f in fighters], ["fighter_id"])
        db.upsert_many(conn, "bouts", bouts, ["bout_id"])
        db.upsert_many(conn, "bout_stats", stats, ["bout_id", "fighter_id"])
    return {"events": events, "fighters": fighters, "bouts": bouts}


def truncate_after(cutoff: str) -> None:
    """Delete everything dated on/after cutoff (simulates the database as it was before the cutoff)."""
    with db.session() as conn:
        ids = [r[0] for r in conn.execute("SELECT event_id FROM events WHERE date >= ?", (cutoff,)).fetchall()]
        for eid in ids:
            conn.execute("DELETE FROM bout_stats WHERE bout_id IN (SELECT bout_id FROM bouts WHERE event_id=?)", (eid,))
            conn.execute("DELETE FROM bouts WHERE event_id=?", (eid,))
            conn.execute("DELETE FROM events WHERE event_id=?", (eid,))
        conn.execute("DELETE FROM ranking_entries WHERE snapshot_id IN (SELECT snapshot_id FROM rankings_snapshots WHERE published_at >= ?)", (cutoff,))
        conn.execute("DELETE FROM rankings_snapshots WHERE published_at >= ?", (cutoff,))
        conn.execute("DELETE FROM pageviews WHERE month >= ?", (cutoff[:7],))


def add_detail_stats(seed: int = 5) -> None:
    """Fill the detail columns make_world leaves empty: strike targets / positions, per-round stats, fighter
    height / reach / stance, finish descriptions and host cities (all derived deterministically from ``seed``)."""
    rnd = random.Random(seed)
    stances = ["Orthodox", "Orthodox", "Southpaw", "Switch"]
    cities = {"United States": "Las Vegas", "Brazil": "Rio de Janeiro", "Russia": "Moscow", "United Kingdom": "London"}
    with db.session() as conn:
        for (fid,) in conn.execute("SELECT fighter_id FROM fighters").fetchall():
            h = rnd.randint(66, 76)
            conn.execute("UPDATE fighters SET height_in=?, reach_in=?, stance=? WHERE fighter_id=?",
                         (h, h + rnd.randint(-2, 5), rnd.choice(stances), fid))
        for (eid, country) in conn.execute("SELECT event_id, country FROM events").fetchall():
            conn.execute("UPDATE events SET city=? WHERE event_id=?", (cities.get(country), eid))
        bouts = conn.execute("SELECT bout_id, method, round, scheduled_rounds FROM bouts").fetchall()
        rows = []
        for bid, method, rd, sched in bouts:
            conn.execute("UPDATE bouts SET time_format=?, details=?, referee=? WHERE bout_id=?",
                         ("5 Rnd (5-5-5-5-5)" if sched == 5 else "3 Rnd (5-5-5)",
                          {"KO/TKO": "Punch to Head At Distance", "SUB": "Rear Naked Choke From Back Control"}.get(method),
                          "Ref A" if rnd.random() < 0.5 else "Ref B", bid))
            for (fid,) in conn.execute("SELECT fighter_id FROM bout_stats WHERE bout_id=?", (bid,)).fetchall():
                tot = {"kd": 0, "sig_landed": 0, "sig_attempted": 0, "td_landed": 0, "td_attempted": 0, "sub_att": 0,
                       "ctrl_sec": 0, "head_landed": 0, "body_landed": 0, "leg_landed": 0, "distance_landed": 0,
                       "clinch_landed": 0, "ground_landed": 0, "rev": 0, "total_landed": 0, "total_attempted": 0}
                for r in range(1, int(rd) + 1):
                    head, body, leg = rnd.randint(2, 15), rnd.randint(0, 5), rnd.randint(0, 6)
                    sig = head + body + leg
                    clinch, ground = rnd.randint(0, sig // 4), rnd.randint(0, sig // 4)
                    rec = {"bout_id": bid, "fighter_id": fid, "round": r, "kd": int(rnd.random() < 0.08),
                           "sig_landed": sig, "sig_attempted": sig + rnd.randint(5, 25), "total_landed": sig + 3,
                           "total_attempted": sig + 30, "td_landed": rnd.randint(0, 1), "td_attempted": 2,
                           "sub_att": int(rnd.random() < 0.15), "rev": int(rnd.random() < 0.05),
                           "ctrl_sec": rnd.randint(0, 120), "head_landed": head, "body_landed": body,
                           "leg_landed": leg, "distance_landed": sig - clinch - ground, "clinch_landed": clinch,
                           "ground_landed": ground}
                    rows.append(rec)
                    for k in tot:
                        tot[k] += rec[k]
                conn.execute("UPDATE bout_stats SET " + ", ".join(f"{k}=?" for k in tot) +
                             " WHERE bout_id=? AND fighter_id=?", (*tot.values(), bid, fid))
        db.upsert_many(conn, "bout_round_stats", rows, ["bout_id", "fighter_id", "round"])


def add_fightmatrix_rows() -> int:
    """FightMatrix-like card rows for every bout: a sequential Elo per fighter (the value before the bout, and after
    it +-30 by the result) and a rank by that rating among the fighters seen so far."""
    elo: dict[str, float] = {}
    rows = []
    bouts = db.query("SELECT b.bout_id, b.event_id, e.date, b.fighter1_id, b.fighter2_id, b.winner_id FROM bouts b "
                     "JOIN events e USING(event_id) ORDER BY e.date, b.bout_order DESC")
    for b in bouts:
        pre = {f: elo.get(f, 1500.0) for f in (b["fighter1_id"], b["fighter2_id"])}
        order = sorted(elo.values(), reverse=True)
        for f in pre:
            post = pre[f] + (30.0 if b["winner_id"] == f else -30.0 if b["winner_id"] else 0.0)
            rank = 1 + sum(1 for v in order if v > pre[f])
            rows.append((f"e{b['event_id']}", f"fm{f}", b["event_id"], b["bout_id"], f, b["date"], f, "Lightweight",
                         rank, 0, pre[f], pre[f] - 5, pre[f] + 5, post, post - 5, post + 5, "event", "now"))
            elo[f] = post
    with db.session() as conn:
        conn.executemany("INSERT OR REPLACE INTO fightmatrix_ranks(fm_event_id, fm_fighter_id, event_id, bout_id, "
                         "fighter_id, event_date, name, division, rank, unranked, elo_pre, elo_mod_pre, glicko_pre, "
                         "elo_post, elo_mod_post, glicko_post, capture, fetched_at) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)
