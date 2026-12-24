"""BonusCast: the Wikipedia bonus-award parser, the within-card normalisation, point-in-time bonus counts and the
export payloads."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ufcpredictor import bonuscast as BC
from ufcpredictor import bonuses as B
from ufcpredictor import db

CARD = {
    "fighters": [("hol", "Max Holloway"), ("kat", "Calvin Kattar"), ("li", "Li Jingliang"), ("ste", "Danny Steve"),
                 ("dic", "Alessio Di Chirico"), ("zak", "Joaquin Buckley"), ("wat", "Michelle Waterson-Gomez"),
                 ("cra", "Paul Craig"), ("ole", "Aleksei Oleinik"), ("su", "Sumudaerji"), ("gsp", "Georges St-Pierre"),
                 ("con", "Carlos Condit"), ("hen", "Johny Hendricks"), ("men", "Ivan Menjivar"), ("x1", "Xavier One"),
                 ("x2", "Yusuf Two")],
}
PAIRS = [("hol", "kat"), ("li", "ste"), ("dic", "zak"), ("wat", "cra"), ("ole", "su"), ("gsp", "con"), ("hen", "men"),
         ("x1", "x2")]
CARD["bouts"] = {f: (f"b{i}", None) for i, (a, b) in enumerate(PAIRS) for f in (a, b)}


def _awards(res):
    return sorted((a["award"], a["bout_id"], a["fighter_id"]) for a in res["awards"])


def test_modern_format_with_two_performances():
    text = """Intro.
==Results==
{| class="wikitable"
| Fight of the Night: nothing here
|}
==Bonus awards==
The following fighters received $50,000 bonuses.<ref>{{Cite web|url=https://x|title=Of course Max Holloway earned an extra $50K}}</ref>
*'''Fight of the Night: [[Max Holloway]] vs. [[Calvin Kattar]]'''
*'''Performance of the Night: [[Li Jingliang]]''' and '''[[Alessio Di Chirico]]'''

== See also ==
* [[List of UFC events]]
"""
    res = B.parse_bonuses(text, CARD)
    assert res["has_section"]
    assert _awards(res) == [("fotn", "b0", None), ("potn", "b1", "li"), ("potn", "b2", "dic")]
    assert res["unmatched"] == []


def test_old_knockout_and_submission_of_the_night_map_to_potn():
    text = """==Bonus awards==
The following fighters received $70,000 bonuses:<ref>{{cite web|url=http://x|title=UFC 154 bonuses}}</ref>
*'''Fight of the Night: Georges St. Pierre vs. Carlos Condit'''
*'''Knockout of the Night: Johny Hendricks'''
*'''Submission of The Night: Ivan Menjivar'''

==Reported payout==
Fight of the Night: Max Holloway vs. Calvin Kattar
"""
    res = B.parse_bonuses(text, CARD)
    assert _awards(res) == [("fotn", "b5", None), ("potn", "b6", "hen"), ("potn", "b6", "men")]
    labels = {a["fighter_id"]: a["label"] for a in res["awards"]}
    assert labels["hen"] == "Knockout of the Night" and labels["men"] == "Submission of the Night"


def test_multiple_winners_spellings_and_unmatched_names():
    text = """==Bonus awards==
*'''Fight of the Night:''' '''Max Holloway vs. Calvin Kattar''' and '''Li Jingliang vs. Danny Steve'''
*'''Performance of the Night: Michelle Waterson, Alexey Oleynik, Su Mudaerji''' and '''Veronica Macedo'''

:{{note|note1}} {{small| 1. Calvin Kattar was disqualified for the Fight of the Night bonus due to missing weight.}}
"""
    res = B.parse_bonuses(text, CARD)
    assert _awards(res) == [("fotn", "b0", None), ("fotn", "b1", None), ("potn", "b3", "wat"),
                            ("potn", "b4", "ole"), ("potn", "b4", "su")]
    assert res["unmatched"] == ["Veronica Macedo"]       # nobody on the card: skipped and counted, never guessed


def test_awards_not_given_and_no_section():
    text = """==Bonus awards==
*'''Fight of the Night:''' No bonus awarded.
*'''Performance of the Night:''' None awarded
*'''Submission of the Night:''' Not awarded as no matches ended by submission
"""
    res = B.parse_bonuses(text, CARD)
    assert res["has_section"] and res["awards"] == [] and res["unmatched"] == []
    res = B.parse_bonuses("==Results==\nXavier One def. Yusuf Two\n", CARD)
    assert res == {"has_section": False, "awards": [], "unmatched": []}


def test_surname_and_link_matching():
    text = """==Bonuses==
* '''Fight of The Night: Holloway vs. Kattar'''
* '''Performance of the Night:''' [[Yusuf Two (fighter)|Yusuf Deux]]
"""
    res = B.parse_bonuses(text, CARD, wiki_titles={"x2": "Yusuf Two (fighter)"})
    assert _awards(res) == [("fotn", "b0", None), ("potn", "b7", "x2")]


def test_normalise_card_sums_to_expected_awards():
    s = np.array([2.0, 0.5, 0.0, -1.0, -1.0, -2.0])
    for k in (1.0, 2.5, 4.0):
        p = BC.normalise_card(s, k)
        assert abs(p.sum() - k) < 1e-6
        assert np.all(np.diff(p) <= 1e-12) and np.all((p > 0) & (p < 1))
    eq = BC.normalise_card(np.zeros(5), 1.0)
    assert np.allclose(eq, 0.2)
    assert BC.normalise_card(np.array([1.0, 0.0]), 5.0).sum() < 2       # never more awards than fights
    # several cards at once
    sc = np.array([1.0, 0.0, 0.0, 3.0, 1.0])
    card = np.array(["a", "a", "a", "b", "b"])
    p = BC.normalise(sc, card, {"a": 1.0, "b": 1.5})
    assert abs(p[:3].sum() - 1.0) < 1e-6 and abs(p[3:].sum() - 1.5) < 1e-6


def test_expected_awards_use_earlier_cards_only():
    rows = []
    for i in range(10):
        d = f"2020-01-{i + 1:02d}"
        for j in range(4):
            rows.append({"card": f"c{i}", "date": d, "fotn": int(j == 0), "potn": int(j < (1 if i < 6 else 3))})
    K = BC.expected_awards(pd.DataFrame(rows), window=5)
    assert K.loc["c0", "k_potn"] == BC.DEFAULT_K["potn"]       # fewer than 5 earlier cards
    assert K.loc["c5", "k_potn"] == 1.0                         # c0-c4: one POTN each
    assert abs(K.loc["c8", "k_potn"] - (1 + 1 + 1 + 3 + 3) / 5) < 1e-9   # c3-c7, never c8 itself


def test_expected_awards_restart_at_the_2026_bonus_regime(monkeypatch):
    monkeypatch.setattr(BC, "REGIME_STARTS", ("2020-02-01",))
    rows = []
    for i in range(40):           # 30 cards before the regime with 3 POTN each, then 10 with 1 each
        d = f"2020-01-{i + 1:02d}" if i < 30 else f"2020-02-{i - 29:02d}"
        for j in range(4):
            rows.append({"card": f"c{i}", "date": d, "fotn": int(j == 0), "potn": int(j < (3 if i < 30 else 1))})
    D = pd.DataFrame(rows)
    K = BC.expected_awards(D, window=30)
    assert K.loc["c33", "k_potn"] == (27 * 3 + 3 * 1) / 30      # 3 regime cards: still the plain window
    assert K.loc["c35", "k_potn"] == 1.0                        # 5 regime cards: only those
    assert BC.live_k(D, window=30, when="2020-03-01")["potn"] == 1.0
    assert BC.live_k(D, window=30, when="2020-01-31")["potn"] == 1.0      # the last card's regime counts


def _k_world(seed=0, shift_year=None):
    """Synthetic bout rows 2000-2011: 30 cards a year, 8 bouts each, random features; POTN per card is noisy around 2
    (around 3.5 from ``shift_year`` on), one FOTN."""
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(2000, 2012):
        for c in range(30):
            d = f"{y}-{1 + c // 3:02d}-{1 + 9 * (c % 3):02d}"
            lam = 3.5 if shift_year is not None and y >= shift_year else 2.0
            n_p = int(min(7, rng.poisson(lam)))
            pot = rng.permutation(8) < n_p
            fot = rng.permutation(8) == 0
            for j in range(8):
                r = {f: float(rng.normal()) for f in BC.FEATURES}
                r.update({c: 0.0 for c in BC.STYLE_INPUTS})
                r.update(card=f"{y}-{c}", date=d, fotn=int(fot[j]), potn=int(pot[j]), main_event=float(j == 0),
                         miss_a=0.0, miss_b=0.0, a_fin=0.2, b_fin=0.2)
                rows.append(r)
    return pd.DataFrame(rows)


def test_k_window_choice_uses_only_cards_before_the_year():
    D = _k_world()
    Y = 2010
    ch = BC.choose_k_window(D, Y)
    assert set(ch) == {"fotn", "potn"} and all(w in BC.K_WINDOWS for w in ch.values())
    # the cards of Y and later are never read: cutting them off or scrambling their outcomes changes nothing
    assert BC.choose_k_window(D[D["date"] < f"{Y}-01-01"], Y) == ch
    S = D.copy()
    late = S["date"] >= f"{Y}-01-01"
    S.loc[late, "potn"] = 1 - S.loc[late, "potn"]
    S.loc[late, "fotn"] = 1
    assert BC.choose_k_window(S, Y) == ch
    # precomputed scores of later years are ignored; a score of a later card is refused
    sc = {a: BC.year_scores(D, a, range(2007, 2012)) for a in ("fotn", "potn")}
    assert BC.choose_k_window(D, Y, sc) == ch
    bad = {a: {2009: pd.concat([sc[a][2009], sc[a][2010]])} for a in ("fotn", "potn")}
    try:
        BC.choose_k_window(D, Y, bad)
        raise AssertionError("a score of a test-year card was accepted")
    except KeyError:
        pass
    # nothing to choose from: the fixed window
    assert BC.choose_k_window(D, 2001) == {"fotn": BC.K_WINDOW, "potn": BC.K_WINDOW}


def test_k_window_choice_follows_the_earlier_years():
    # a stable rate favours the longest window, a level shift in the earlier years a shorter one
    stable, shifted = BC.choose_k_window(_k_world(1), 2010), BC.choose_k_window(_k_world(1, shift_year=2007), 2010)
    assert stable["potn"] == max(BC.K_WINDOWS) and shifted["potn"] < stable["potn"]
    assert stable["fotn"] == BC.K_WINDOW         # one FOTN on every card: all windows tie -> the default
    D = _k_world(2)
    K = BC.selected_k(D, {2010: {"fotn": 80, "potn": 20}})
    k80, k20, k30 = BC.expected_awards(D, 80), BC.expected_awards(D, 20), BC.expected_awards(D, 30)
    assert K.loc["2010-5", "k_fotn"] == k80.loc["2010-5", "k_fotn"] and K.loc["2010-5", "k_potn"] == k20.loc["2010-5", "k_potn"]
    assert K.loc["2009-5", "k_potn"] == k30.loc["2009-5", "k_potn"]          # no choice for 2009: K_WINDOW


def test_bonus_history_is_point_in_time(tmp_db):
    with db.session() as conn:
        for row in (("e1", "b1", None, "fotn", "2020-01-01"), ("e1", "b1", "a", "potn", "2020-01-01"),
                    ("e2", "b2", "a", "potn", "2020-02-01")):
            conn.execute("INSERT INTO bonus_awards(event_id, bout_id, fighter_id, award, event_date) VALUES (?,?,?,?,?)", row)
    bouts = pd.DataFrame([{"bout_id": "b1", "fighter1_id": "a", "fighter2_id": "b", "date": "2020-01-01"},
                          {"bout_id": "b2", "fighter1_id": "a", "fighter2_id": "c", "date": "2020-02-01"},
                          {"bout_id": "b3", "fighter1_id": "a", "fighter2_id": "b", "date": "2020-03-01"}])
    h = BC.BonusHistory(bouts)
    assert h.counts("a", "2020-01-01") == (0.0, 0.0, 0.0)       # the event itself is not known yet
    assert h.counts("a", "2020-02-01") == (1.0, 1.0, 2.0)
    assert h.counts("a", "2020-03-01") == (1.0, 2.0, 3.0)
    assert h.counts("b", "2020-03-01") == (1.0, 0.0, 1.0)       # Fight of the Night counts for both fighters
    assert h.counts(None, "2020-03-01") == (0.0, 0.0, 0.0)


def test_card_metrics_baselines():
    p = np.array([0.6, 0.3, 0.1, 0.5, 0.3, 0.2])
    y = np.array([1, 0, 0, 0, 1, 0])
    m = BC.card_metrics(p, y, np.array(["a"] * 3 + ["b"] * 3), "fotn")
    assert m["n_cards"] == 2 and m["top1"] == 0.5 and m["hit_top2"] == 1.0
    assert 0 < m["log_loss"] < 1


def test_weight_misses_from_weigh_in_reports_only(tmp_db):
    rows = [("e1", "a", "2020-01-01", "At the weigh-ins, A weighed in at 157.5 pounds, 1.5 pounds over the limit."),
            ("e1", "b", "2020-01-01", "Fight of the Night: A vs. B (B was ineligible due to missing weight at the weigh-ins)"),
            ("e2", "c", "2020-02-01", "The bout was originally scheduled for an earlier event, but C missed weight at the weigh-ins."),
            ("e2", "d", "2020-02-01", "D missed weight by two pounds."),
            ("e3", "e", "2020-03-01", "Afterwards, E stated his win should have an asterisk, since he was overweight.")]
    with db.session() as conn:
        for r in rows:
            conn.execute("INSERT INTO weight_misses(event_id, fighter_id, event_date, sentence) VALUES (?,?,?,?)", r)
    # post-fight notes (bonus lines, results) and misses at an earlier event are not used
    assert BC.weight_misses() == {("a", "2020-01-01"), ("d", "2020-02-01")}


def _snapshot(published_at, entries):
    """entries: (division, rank, is_champion, fighter_id)."""
    with db.session() as conn:
        sid = conn.execute("INSERT INTO rankings_snapshots(source, published_at, revision_id, n_entries) VALUES "
                           "('wikipedia', ?, ?, ?)", (published_at, published_at, len(entries))).lastrowid
        for d, r, c, f in entries:
            conn.execute("INSERT INTO ranking_entries(snapshot_id, division, rank, is_champion, is_interim, fighter_name, "
                         "fighter_id) VALUES (?,?,?,?,0,?,?)", (sid, d, r, c, f.upper(), f))


def test_rank_inputs_use_rankings_published_before_the_event_day(tmp_db):
    from ufcpredictor.features.context import RankingsHistory

    _snapshot("2020-01-01T10:00:00Z", [("Lightweight", 0, 1, "champ"), ("Lightweight", 3, 0, "a"), ("Lightweight", 5, 0, "b"),
                                      ("P4P", 2, 0, "champ")])
    # published on the event day: the card is settled by then, so it must not be used for that event
    _snapshot("2020-01-11T03:00:00Z", [("Lightweight", 0, 1, "a"), ("Lightweight", 1, 0, "b"), ("Lightweight", 2, 0, "c")])
    R = RankingsHistory()
    ids_a, ids_b, titles = ["a", "champ", "c"], ["b", "x", "y"], [False, True, False]
    E = BC.extra_inputs(R, BC.HighlightHistory(), None, ids_a, ids_b, "2020-01-11", titles)
    assert E["rank_n"].tolist() == [2.0, 1.0, 0.0]
    assert E["rank_best"].tolist() == [3.0, 0.0, BC.UNRANKED] and E["rank_worst"].tolist() == [5.0, BC.UNRANKED, BC.UNRANKED]
    assert E["rank_both"].tolist() == [1.0, 0.0, 0.0] and E["rank_p4p"].tolist() == [0.0, 1.0, 0.0]
    assert E["title_shot"].tolist() == [1.0, 0.0, 0.0]       # two top-5 contenders, not a title fight
    later = BC.extra_inputs(R, BC.HighlightHistory(), None, ids_a, ids_b, "2020-01-12", titles)
    assert later["rank_best"].tolist()[0] == 0.0             # the next day the newer snapshot applies
    # before the first snapshot: unknown (NaN, imputed to a constant within the card), not "unranked"
    early = BC.extra_inputs(R, BC.HighlightHistory(), None, ids_a, ids_b, "2019-12-31", titles)
    assert early[BC.RANK_INPUTS].isna().all().all()


def test_segment_inputs_from_the_same_event_only(tmp_db):
    with db.session() as conn:
        for cid, ev, a, b, seg in (("1", "e1", "a", "b", "main"), ("2", "e1", "c", "d", "main"), ("3", "e1", "e", "f", "prelims1"),
                                   ("4", "e1", "g", "h", "prelims1"), ("5", "e1", "i", "j", "prelims2"),
                                   ("6", "e2", "a", "b", "prelims2"), ("7", "e3", "a", "b", "main")):
            conn.execute("INSERT INTO bout_start_times(espn_competition_id, espn_event_id, event_id, fighter1_id, fighter2_id, "
                         "card_segment) VALUES (?,?,?,?,?,?)", (cid, ev, ev, a, b, seg))
    S = BC.segment_inputs("e1", ["a", "d", "e", "h", "i"], ["b", "c", "f", "g", "j"])   # corner order does not matter
    assert S["main_card"].tolist() == [1, 1, 0, 0, 0] and S["early_prelims"].tolist() == [0, 0, 0, 0, 1]
    assert S["segment_pos"].tolist() == [0, 1, 0, 1, 0] and S["segment_from_bottom"].tolist() == [1, 0, 1, 0, 0]
    assert S["featured_prelim"].tolist() == [0, 0, 1, 0, 0] and S["main_card_opener"].tolist() == [0, 1, 0, 0, 0]
    # e3 lists only one of the two bouts: no segments for that card (the slot features carry the position alone)
    assert BC.segment_inputs("e3", ["a", "c"], ["b", "d"]).isna().all().all()
    assert BC.segment_inputs(None, ["a"], ["b"]).isna().all().all()


def test_highlight_history_is_point_in_time(tmp_db):
    with db.session() as conn:
        for eid, d in (("e1", "2020-01-01"), ("e2", "2020-02-01"), ("e3", "2020-03-01")):
            conn.execute("INSERT INTO events(event_id, name, date, status, source) VALUES (?,?,?,'completed','test')", (eid, eid, d))
        for bid, eid, w, m, det in (("b1", "e1", "a", "KO/TKO", "Kick to Head At Distance"),
                                    ("b2", "e2", "a", "KO/TKO", "Spinning Back Fist Head"),
                                    ("b3", "e2", "c", "SUB", "Flying Triangle"),
                                    ("b4", "e3", "a", "KO/TKO", "Punch to Head At Distance"),
                                    ("b5", "e3", "c", "KO/TKO", "Kick to Head At Distance")):
            conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name, "
                         "winner_id, result, method, details, source) VALUES (?,?,0,?,'z','A','Z',?,'win',?,?,'test')",
                         (bid, eid, w, w, m, det))
    h = BC.HighlightHistory()
    assert h.counts("a", "2020-01-01") == (0.0, 0.0, 0.0)          # the event itself is not known yet
    assert h.counts("a", "2020-02-01") == (1.0, 0.0, 1.0)
    assert h.counts("a", "2020-03-01") == (1.0, 1.0, 2.0)          # a punch KO is not a highlight finish
    assert h.counts("a", "2021-01-01") == (1.0, 1.0, 2.0)
    assert h.counts("c", "2020-03-01") == (0.0, 1.0, 1.0) and h.counts("z", "2021-01-01") == (0.0, 0.0, 0.0)
    E = BC.highlight_inputs(h, ["a"], ["c"], "2021-01-01")
    assert E.iloc[0].to_dict() == {"highlight_sum": 4.0, "highlight_max": 2.0, "highlight_n": 2.0, "head_kick_sum": 2.0,
                                   "spin_fly_sum": 2.0}


def test_tested_inputs_are_switched_off():
    for a in ("fotn", "potn"):
        assert not set(BC.RANK_INPUTS + BC.SEGMENT_INPUTS + BC.HIGHLIGHT_INPUTS) & set(BC.AWARD_FEATURES[a])


def test_potn_eligibility_rule():
    off = BC.potn_offset([0, 1, 0, 1], [0, 0, 1, 1], [0.3, 0.3, 0.3, 0.3], [0.1, 0.1, 0.1, 0.1])
    m = np.exp(off)
    assert m[0] == 1.0                                              # nobody missed weight
    r = BC.MISS_POTN_FACTOR
    assert abs(m[1] - (1 - 0.75 * (1 - r))) < 1e-9                 # A (3/4 of the finish chances) missed weight
    assert abs(m[2] - (1 - 0.25 * (1 - r))) < 1e-9
    assert abs(m[3] - r) < 1e-9                                     # both missed: almost no chance
    # the rule only moves the card's expected POTN between bouts
    X = pd.DataFrame({"miss_a": [1.0, 0, 0], "miss_b": [0, 0, 0.0], "a_fin": [0.5] * 3, "b_fin": [0.5] * 3})

    class Flat:
        def score(self, X):
            return np.zeros(len(X))
    p = BC.normalise_card(BC.card_scores(Flat(), X, "potn"), 1.5)
    assert abs(p.sum() - 1.5) < 1e-6 and p[0] < p[1] and abs(p[1] - p[2]) < 1e-12
    assert np.allclose(BC.card_scores(Flat(), X, "fotn"), 0.0)     # FOTN: no rule (the bout can still win it)


def _live():
    def bout(i, a, b, pf, pp):
        return {"fighter1": {"fighter_id": a, "name": a.title()}, "fighter2": {"fighter_id": b, "name": b.title()},
                "is_main_event": i == 0, "card_position": i, "title_fight": False, "weight_class": "Lightweight",
                "p_fotn": pf, "p_potn": pp, "rank_fotn": 0, "rank_potn": 0, "fotn_reason": f"reason f{i}",
                "potn_reason": f"reason p{i}", "potn_lean": {"fighter_id": a, "name": a.title()}}

    bouts = [bout(0, "aa", "bb", 0.3, 0.4), bout(1, "cc", "dd", 0.5, 0.2), bout(2, "ee", "ff", 0.2, 0.9)]
    for key in ("fotn", "potn"):
        order = sorted(range(3), key=lambda i: -bouts[i][f"p_{key}"])
        for r, i in enumerate(order):
            bouts[i][f"rank_{key}"] = r + 1
    return {"as_of": "2026-11-18", "model": {"name": "BonusCast", "label": "BonusCast 1.0"},
            "evaluation": {"years": [2012, 2026]},
            "events": [{"event": {"event_id": "espn:1", "name": "UFC 999", "date": "2026-12-01", "path": "/predictions/ufc-999"},
                        "expected": {"fotn": 1.0, "potn": 2.8}, "bouts": bouts}]}


def test_export_shape_and_page_text():
    from ufcpredictor import seo

    idx, files = BC.export_payloads(_live())
    assert idx["events"] == [{"event_id": "espn:1", "name": "UFC 999", "date": "2026-12-01", "bouts": 3,
                              "top_fotn": "Cc vs. Dd"}]
    f = files["espn:1"]
    assert set(f) >= {"event", "as_of", "model", "expected", "bouts", "top_fotn", "top_potn", "evaluation", "disclaimer"}
    assert [x["fight"] for x in f["top_fotn"]] == ["Cc vs. Dd", "Aa vs. Bb", "Ee vs. Ff"]
    assert f["top_potn"][0] == {"fight": "Ee vs. Ff", "p": 0.9, "lean": "Ee", "reason": "reason p2"}
    assert {"p_fotn", "p_potn", "rank_fotn", "rank_potn", "fotn_reason", "potn_reason", "potn_lean"} <= set(f["bouts"][0])
    assert "not betting advice" in f["disclaimer"]
    sec = seo.bonus_section(f)
    assert sec["fotn"][0]["line"] == "Cc vs. Dd - 50%: reason f1"
    assert sec["potn"][0]["line"] == "Ee vs. Ff - 90%, most likely for Ee: reason p2"
    assert "about 1 Fight of the Night and 3 Performance of the Night" in sec["intro"]
    html = seo.bonus_html(sec)
    assert "<h2>Bonus picks</h2>" in html and "Cc vs. Dd - 50%: reason f1" in html
    bb = seo.bonus_bout(f, {"fighter_id": "dd", "name": "Dd"}, {"fighter_id": "cc", "name": "Cc"})
    assert bb["line"].startswith("Fight of the Night: 50% (#1 of 3 fights on the card). Performance of the Night: 20% (#3 of 3)")
    assert seo.bonus_bout(f, {"fighter_id": "zz", "name": "Z"}, {"fighter_id": "cc", "name": "Cc"}) is None
    # no gambling language in what the site shows
    text = (html + seo.bonus_bout_html(bb) + f["disclaimer"]).lower()
    for w in ("odds", "parlay", "lock", "bet ", "sportsbook", " ev "):
        assert w not in text


def test_model_names():
    from ufcpredictor import model_names

    assert model_names.label("bonus") == "BonusCast 2.5"
    assert model_names.all_models()["bonus"]["name"] == "BonusCast"


# ------------------------------------------------------------------------------------------- end to end (synthetic)
def _bonus_world():
    import random
    from datetime import date, timedelta

    from helpers import make_world

    n = 130
    w = make_world(n_events=n, fighters_per_div=30, start=date.today() - timedelta(days=14 * n + 20))
    rnd = random.Random(1)
    by_event: dict[str, list[dict]] = {}
    for b in w["bouts"]:
        by_event.setdefault(b["event_id"], []).append(b)
    dates = {e["event_id"]: e["date"] for e in w["events"]}
    with db.session() as conn:
        for eid, bs in by_event.items():
            # Fight of the Night: the main event half the time; POTN: the winners of the first two finishes
            f = bs[0] if rnd.random() < 0.5 else rnd.choice(bs)
            rows = [(eid, f["bout_id"], None, "fotn")]
            fin = [b for b in bs if b["method"] in ("KO/TKO", "SUB")]
            rows += [(eid, b["bout_id"], b["winner_id"], "potn") for b in fin[:2]]
            for r in rows:
                conn.execute("INSERT INTO bonus_awards(event_id, bout_id, fighter_id, award, label, event_date, source) "
                             "VALUES (?,?,?,?,?,?, 'test')", (*r, "x", dates[eid]))
            conn.execute("INSERT INTO bonus_state(title, event_id, event_date, parser_version, has_section, fotn, potn, "
                         "unmatched) VALUES (?,?,?,?,1,?,?,0)", (eid, eid, dates[eid], B.PARSER_VERSION, 1, len(rows) - 1))
    return w


def test_a_result_without_a_weight_class_does_not_stop_training(tmp_db):
    """UFCStats lists some bouts without a division ('UFC BMF Title Bout', December 2026): pandas reads that as NaN."""
    w = _bonus_world()
    bid = w["bouts"][-1]["bout_id"]
    with db.session() as conn:
        conn.execute("UPDATE bouts SET weight_class=NULL WHERE bout_id=?", (bid,))
    D = BC.training_rows(start="2000-01-01").set_index("bout_id")
    assert np.isnan(D.loc[bid, "weight_lbs"]) and D.loc[bid, "womens"] == 0


def test_train_live_log_and_score(tmp_db):
    import json
    from datetime import date, timedelta

    from helpers import truncate_after

    w = _bonus_world()
    b0 = w["bouts"][5]
    with db.session() as conn:
        conn.execute("INSERT INTO weight_misses(event_id, fighter_id, event_date, bout_id, sentence) VALUES (?,?,?,?,?)",
                     (b0["event_id"], b0["fighter1_id"], next(e["date"] for e in w["events"] if e["event_id"] == b0["event_id"]),
                      b0["bout_id"], "At the weigh-ins, X missed weight."))
    D = BC.training_rows()
    assert D.loc[D["bout_id"] == b0["bout_id"], "miss_n"].tolist() == [1.0] and D["miss_n"].sum() == 1
    assert D["card"].nunique() == 130 and set(D["fotn"].unique()) == {0, 1}
    assert D["sty_pace"].notna().mean() > 0.5 and D["sty_unknown"].max() == 2      # styles from earlier bouts only
    assert (D.groupby("card")["fotn"].sum() == 1).all()
    T = w["events"][100]["date"]
    before = D[D["date"] < T].reset_index(drop=True)
    res = BC.train(with_backtest=True)
    assert res["backtest"]["available"] and res["kinds"]["fotn"] in BC.KINDS
    kw = res["backtest"]["k_windows"]
    assert kw and all(c[a] in BC.K_WINDOWS for c in kw.values() for a in ("fotn", "potn"))
    for Y, c in kw.items():      # the backtest's choice for year Y = the choice from the cards before Y alone
        assert c == BC.choose_k_window(D[D["date"] < f"{Y}-01-01"].copy(), Y)
    assert res["k_windows"] == BC.choose_k_window(D, date.today().year) == BC.load()["k_windows"]
    assert BC.load()["k"] == BC.live_k(D, res["k_windows"])
    res2 = BC.train(with_backtest=False)          # the daily run reuses the stored choice
    assert res2["k_windows"] == res["k_windows"]
    comp = {c["model"] for c in res["backtest"]["fotn"]["comparison"]}
    assert comp == set(BC.KINDS) | set(BC.BASELINES)
    art = tmp_db / "artifacts" / "bonuscast_backtest.json"
    assert art.exists() and json.loads(art.read_text())["fotn"]["selected_model"] in BC.KINDS
    # an announced card
    future = (date.today() + timedelta(days=12)).isoformat()
    fs = [f["fighter_id"] for f in w["fighters"]][:8]
    with db.session() as conn:
        conn.execute("INSERT INTO events(event_id, name, date, event_type, status, source) VALUES "
                     "('up1', 'UFC 999: A vs. B', ?, 'numbered', 'scheduled', 'test')", (future,))
        for i in range(4):
            a, b = fs[2 * i], fs[2 * i + 1]
            conn.execute("INSERT INTO scheduled_bouts(event_id, source, bout_order, is_main_event, fighter1_name, fighter2_name,"
                         " fighter1_id, fighter2_id, weight_class, first_seen_at, last_seen_at) VALUES "
                         "('up1','espn',?,?,?,?,?,?,'Lightweight',?,?)",
                         (i, int(i == 0), a.upper(), b.upper(), a, b, db.utcnow_iso(), db.utcnow_iso()))
        # fighter fs[2] missed weight at the Friday weigh-ins of the upcoming card
        conn.execute("INSERT INTO weight_misses(event_id, fighter_id, event_date, sentence) VALUES ('up1', ?, ?, ?)",
                     (fs[2], future, "At the weigh-ins, C weighed in at 158 pounds, two pounds over the limit."))
    live = BC.live_predictions()
    assert len(live["events"]) == 1
    ev = live["events"][0]
    miss = next(b for b in ev["bouts"] if b["fighter1"]["fighter_id"] == fs[2])
    assert miss["potn_reason"] == f"{miss['fighter1']['name']} missed weight - not eligible for a bonus"
    assert miss["potn_lean"]["fighter_id"] == fs[3] and miss["missed_weight"] == [miss["fighter1"]["name"]]
    assert all(b["missed_weight"] == [] for b in ev["bouts"] if b is not miss)
    k = BC.load()["k"]
    assert abs(sum(b["p_fotn"] for b in ev["bouts"]) - k["fotn"]) < 1e-5
    assert abs(sum(b["p_potn"] for b in ev["bouts"]) - k["potn"]) < 1e-5
    assert sorted(b["rank_fotn"] for b in ev["bouts"]) == [1, 2, 3, 4]
    assert all(b["fotn_reason"] and b["potn_reason"] for b in ev["bouts"])
    idx, files = BC.export_payloads(live)
    json.dumps(idx)
    json.dumps(files)
    assert files["up1"]["event"]["path"] == "/predictions/ufc-999"
    # log, then score once the card's bonuses are stored
    assert BC.log_predictions(live)["logged"] == 4
    today = date.today().isoformat()
    with db.session() as conn:
        conn.execute("UPDATE events SET status='completed', date=? WHERE event_id='up1'", (today,))
        conn.execute("UPDATE bonus_log SET event_date=?", (today,))
        conn.execute("INSERT INTO bouts(bout_id, event_id, bout_order, fighter1_id, fighter2_id, fighter1_name, fighter2_name,"
                     " result, source) VALUES ('upb0','up1',0,?,?,'A','B','win','test')", (fs[0], fs[1]))
        conn.execute("INSERT INTO bonus_awards(event_id, bout_id, award, event_date) VALUES ('up1','upb0','fotn',?)", (today,))
    assert BC.score_predictions()["scored"] == 1
    summ = BC.live_summary()
    assert summ["n_events"] == 1 and summ["recent_events"][0]["fotn_winner"].startswith(ev["bouts"][0]["fighter1"]["name"])
    # point in time: the rows of the cards before T do not change when everything from T on is deleted
    truncate_after(T)
    after = BC.training_rows()
    after = after[after["date"] < T].reset_index(drop=True)
    pd.testing.assert_frame_equal(before[BC.FEATURES], after[BC.FEATURES])
    pd.testing.assert_frame_equal(before[BC.EXTRA_INPUTS], after[BC.EXTRA_INPUTS])
    assert all(c in ev["bouts"][0] for c in ("p_fotn", "p_potn")) and not any(c in ev["bouts"][0] for c in BC.EXTRA_INPUTS)
