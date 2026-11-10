"""Pre-UFC records: record-table parsing and point-in-time counting."""
from __future__ import annotations

from ufcpredictor.sources import pre_ufc as P

ARTICLE = """
Intro text.
==Mixed martial arts record==
===Professional===
{{MMArecordbox|ko-wins=2}}
{{MMA record start}}
|-
|{{yes2}}Win
|align=center|4–1
|[[Some Fighter]]
|TKO (punches)
|[[UFC 300]]
|{{dts|2024|April|13}}
|align=center|1
|align=center|2:00
|[[Las Vegas]]
|
|-
|{{no2}}Loss
|align=center|3–1
|Other Guy
|Submission (rear-naked choke)
|Regional FC 9
|{{dts|2023|May|1}}
|align=center|2
|align=center|3:00
|Somewhere
|
|-
|{{yes2}}Win
|align=center|3–0
|Third Guy
|Decision (unanimous)
|Regional FC 5
|{{dts|2022|June|1}}
|align=center|3
|align=center|5:00
|Somewhere
|
|-
|{{yes2}}Win
|align=center|2–0
|Fourth Guy
|KO (punch)
|Regional FC 3
|{{dts|2021|June|1}}
|align=center|1
|align=center|0:30
|Somewhere
|
|-
|{{yes2}}Win
|align=center|1–0
|Fifth Guy
|Submission (armbar)
|Regional FC 1
|{{dts|2020|June|1}}
|align=center|1
|align=center|1:00
|Somewhere
|
{{end}}

==Amateur record==
{{MMA record start}}
|-
|{{yes2}}Win
|align=center|1–0
|Amateur Guy
|KO (punch)
|Am 1
|{{dts|2019|June|1}}
|align=center|1
|align=center|0:30
|Somewhere
|
{{end}}
"""


def test_parse_record_reads_professional_table_only():
    rows = P.parse_record(ARTICLE)
    assert len(rows) == 5                          # the amateur fight is not counted
    assert rows[0]["date"] == "2020-06-01" and rows[-1]["event"] == "UFC 300"
    assert [r["result"] for r in rows] == ["W", "W", "W", "L", "W"]
    assert [r["method"] for r in rows] == ["SUB", "KO", "DEC", "SUB", "KO"]


def test_summary_counts_only_fights_before_the_debut():
    s = P.summarise(P.parse_record(ARTICLE), "2024-04-13")
    assert s["n_fights"] == 4 and s["wins"] == 3 and s["losses"] == 1
    assert s["ko_wins"] == 1 and s["sub_wins"] == 1 and s["dec_wins"] == 1 and s["sub_losses"] == 1
    assert s["streak"] == 0                         # lost the last fight before the debut
    assert P.summarise(P.parse_record(ARTICLE), "2023-01-01")["streak"] == 3


def test_article_without_a_record_table():
    assert P.parse_record("==Early life==\nNothing here.") == []


def test_records_listing_ufc_fights_before_the_debut_are_rejected():
    rows = P.parse_record(ARTICLE)
    assert not P.inconsistent(rows, "2024-04-13")          # UFC 300 is the debut itself
    assert P.inconsistent(rows, "2025-01-01")              # a "pre-UFC" record containing UFC 300
    assert not P.inconsistent([{"date": "2024-05-18", "event": "Road to UFC Season 3: Episode 2"}], "2024-08-24")


def test_old_table_layouts():
    old = """==MMA record==
{{start box}}
|-
|align="center"| '''Result'''
|align="center"| '''Record'''
|align="center"| '''Opponent'''
|align="center"| '''Method'''
|align="center"| '''Event'''
|align="center"| '''Date'''
|-
|{{yes2}}Win
|2-0
|A
|Submission (armbar)
|CG 10
|11/29/2008
|-
|{{yes2}}Win
|1-0
|B
|KO
|CG 9
|06/01/2008
{{end box}}
"""
    rows = P.parse_record(old)
    assert [(r["date"], r["method"]) for r in rows] == [("2008-06-01", "KO"), ("2008-11-29", "SUB")]
