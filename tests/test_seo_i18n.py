"""Spanish / Portuguese event and fight pages (ufcpredictor/seo_i18n.py)."""
import html as H
import re
from pathlib import Path

from test_seo import _site

from ufcpredictor import seo, seo_i18n as I

FIGHT = "charles-oliveira-vs-diego-lopes-ufc-335"
GROUPS = {  # one page in three languages: en / es / pt paths
    "hub": ("/predictions", "/es/predicciones", "/pt/palpites"),
    "event": ("/predictions/ufc-335", "/es/predicciones/ufc-335", "/pt/palpites/ufc-335"),
    "hypothetical": ("/predictions/ufc-340", "/es/predicciones/ufc-340", "/pt/palpites/ufc-340"),
    "fight": (f"/fights/{FIGHT}", f"/es/peleas/{FIGHT}", f"/pt/lutas/{FIGHT}"),
}


def _read(out: Path, path: str) -> str:
    return (out / (path.lstrip("/") + ".html")).read_text(encoding="utf-8")


def _head(s: str) -> str:
    return s.split("</head>", 1)[0]


def _alternates(s: str) -> dict[str, str]:
    return dict(re.findall(r'<link rel="alternate" hreflang="([^"]+)" href="([^"]+)"', _head(s)))


def _text(s: str) -> str:
    """The visible text of the page body, without the text of links (event and fighter names)."""
    body = re.search(r'<div id="root">(.*)</div>', s, re.S).group(1)
    body = re.sub(r"<a [^>]*>.*?</a>", " ", body, flags=re.S)
    return H.unescape(re.sub(r"<[^>]+>", " ", body))


def _build(tmp_path: Path) -> Path:
    out = _site(tmp_path)
    seo.build(out, [])
    return out


def test_dates_numbers_and_factors():
    assert I.nice_date("2026-12-12", "es") == "sábado, 12 de diciembre de 2026"
    assert I.nice_date("2026-12-12", "pt") == "sábado, 12 de dezembro de 2026"
    assert I.nice_date("2027-03-01", "pt", weekday=False) == "1 de março de 2027"
    assert I.on_date("2026-12-11", "pt") == "na sexta-feira, 11 de dezembro de 2026"
    assert I.on_date("2026-12-12", "pt") == "no sábado, 12 de dezembro de 2026"
    assert I.on_date(None, "es") == "en una fecha por anunciar"
    assert I.num(5819, "pt") == "5.819" and I.num(5819, "es") == "5819" and I.num(15819, "es") == "15 819"
    assert I.pct(0.057, "es", 1) == "5,7%"
    assert I.place("Las Vegas, Nevada, U.S.", "es") == "Las Vegas, Nevada, EE. UU."
    assert I.place("Sao Paulo, Sao Paulo, Brazil", "pt") == "São Paulo, São Paulo, Brasil"
    d = I.factor_detail("Charles Oliveira: 37.2 years · Diego Lopes: 1,612 avg opponent Elo", ("Charles Oliveira", "Diego Lopes"), "pt")
    assert d == "Charles Oliveira: 37,2 anos · Diego Lopes: 1.612 de Elo médio dos adversários"
    assert I.factor_detail("A B: won 3 in a row · C D: 9 months out", ("A B", "C D"), "es") == \
        "A B: 3 victorias seguidas · C D: 9 meses sin pelear"
    assert I.factor_detail("A B: southpaw · C D: orthodox", ("A B", "C D"), "pt") == "A B: canhoto · C D: destro"
    assert I.factor_label({"key": "takedowns", "label": "Takedown offence"}, "es") == "Ataque de derribos"
    # every factor of the fight picks has a translation, the hidden-input ones and their sentences included
    from ufcpredictor import fight_picks as F

    assert {f[0]: f[1] for f in F.FACTORS} == {k: v[0] for k, v in I.FACTORS.items()}
    past = "A B rates higher on earlier fights: results, how one-sided they were and who was expected to win them."
    assert "quién era favorito" in I.factor_detail(past, ("A B", "C D"), "es") and "quem era favorito" in I.factor_detail(past, ("A B", "C D"), "pt")
    wider = "A B has the stronger record counting fights outside the UFC too."
    assert I.factor_detail(wider, ("A B", "C D"), "es") == "A B tiene mejor récord si se cuentan también las peleas fuera de UFC."
    assert I.factor_label({"label": "Age"}, "pt") == "Idade"   # older data without the key


def test_localized_pages_exist_and_are_static(tmp_db, tmp_path):
    out = _build(tmp_path)
    for en, es, pt in GROUPS.values():
        for p in (en, es, pt):
            assert (out / (p.lstrip("/") + ".html")).exists(), p
        for p, lang in ((es, "es"), (pt, "pt-BR")):
            s = _read(out, p)
            assert f'<html lang="{lang}"' in s
            assert f'<link rel="canonical" href="https://mmapredictor.net{p}"' in s
            assert '<div id="root"><div class="prerender pre-static" data-static=' in s   # the app leaves it alone
            assert "<noscript>" not in s
            assert f'href="{en}" hreflang="en"' in s   # language switcher + link to the interactive English page
    assert (out / "es" / "peleas" / "jiri-prochazka-vs-navajo-stirling-ufc-335.html").exists()
    # English shells keep the app, with an Open Graph locale
    en = _read(out, "/predictions/ufc-335")
    assert '<div id="root"><div class="prerender">' in en and 'og:locale" content="en_US"' in en


def test_hreflang_reciprocal(tmp_db, tmp_path):
    out = _build(tmp_path)
    base = "https://mmapredictor.net"
    for name, (en, es, pt) in GROUPS.items():
        want = {"en": base + en, "es": base + es, "pt": base + pt, "x-default": base + en}
        for p in (en, es, pt):
            assert _alternates(_read(out, p)) == want, (name, p)
    s = _read(out, GROUPS["fight"][2])
    assert '<meta property="og:locale" content="pt_BR" />' in s and 'og:locale:alternate" content="es_ES"' in s
    # pages without translations get no alternates
    assert "hreflang" not in _head(_read(out, "/simulator"))


def test_translated_text(tmp_db, tmp_path):
    out = _build(tmp_path)
    es_ev, pt_ev = _read(out, GROUPS["event"][1]), _read(out, GROUPS["event"][2])
    es_f, pt_f = _read(out, GROUPS["fight"][1]), _read(out, GROUPS["fight"][2])
    assert "<title>Predicciones UFC 335: Charles Oliveira vs. Diego Lopes y todas las peleas | MMA Predictor</title>" in es_ev
    assert "<title>Palpite Charles Oliveira x Diego Lopes: previsão, método e round | UFC 335 | MMA Predictor</title>" in pt_f
    t = _text(es_ev)
    assert "se celebra el sábado, 12 de diciembre de 2099, en Las Vegas, Nevada, EE. UU." in t
    assert ("En la pelea estelar, el modelo" in t and "pronostica una victoria de Diego Lopes sobre Charles Oliveira "
            "(62% de probabilidad), muy probablemente por nocaut en el primer round" in t)
    assert "Solo predicciones, no son consejos de apuestas." in t and "Preguntas frecuentes" in t
    assert "¿Cuándo es UFC 335?" in t and "¿Qué precisión tienen estas predicciones?" in t
    assert "Probado con 5819 peleas pasadas de UFC (2015-2026)" in t
    assert "Pronóstico" in t and "% de victoria" in t and "Confianza" in t and "Moderada" in t
    t = _text(pt_ev)
    assert "O UFC 335: Oliveira vs. Lopes acontece no sábado, 12 de dezembro de 2099, em Las Vegas, Nevada, EUA." in t
    assert "Apenas previsões, não são dicas de apostas." in t and "Perguntas frequentes" in t
    assert "Testado em 5.819 lutas passadas do UFC" in t
    t = _text(es_f)
    assert "en la pelea estelar (5 rounds, peso ligero) de UFC 335: Oliveira vs. Lopes" in t
    assert "por sumisión: 20%" in t and "Diego Lopes por nocaut (KO/TKO)" in t
    assert "Por qué este pronóstico" in t and "Edad" in t and "Lo que más pesa a favor de Diego Lopes: edad." in t
    assert "¿Quién ganará Charles Oliveira vs. Diego Lopes?" in t
    t = _text(pt_f)
    assert "na luta principal (5 rounds, peso-leve) do UFC 335" in t
    assert "por nocaute no primeiro round" in t and "Diego Lopes por finalização" in t and "Idade" in t
    assert "Quem vence Charles Oliveira x Diego Lopes?" in t
    hyp = _text(_read(out, GROUPS["hypothetical"][1]))
    assert "UFC 340 todavía no figura en el calendario oficial de UFC" in hyp and "Peso ligero" in hyp
    hub = _read(out, GROUPS["hub"][2])
    assert 'href="/pt/palpites/ufc-335"' in hub and 'href="/pt/palpites/ufc-340"' in hub
    assert "Palpites e previsões do UFC para os próximos eventos" in _text(hub)


ENGLISH = re.compile(r"\b(prediction|predictions|to win|to beat|most likely|takes place|main event|Who will|How accurate|"
                     r"by KO|by submission|by decision|Frequently asked|Win %|Confidence|Method|Why this pick|Strong|Lean|"
                     r"Toss-up|Pick|round \d|in round|Age|years|The model|title fight|Not announced|Below)\b")


def test_no_english_leftovers(tmp_db, tmp_path):
    out = _build(tmp_path)
    for _, es, pt in GROUPS.values():
        for p in (es, pt):
            s = _read(out, p)
            title = H.unescape(re.search(r"<title>(.*?)</title>", s).group(1))
            desc = H.unescape(re.search(r'<meta name="description" content="([^"]*)"', s).group(1))
            for part in (title, desc, _text(s)):
                m = ENGLISH.search(part.replace("MMA Predictor", ""))
                assert not m, (p, m.group(0), part[max(0, m.start() - 60): m.end() + 40])


def test_sitemap_redirects_indexnow(tmp_db, tmp_path):
    out = _build(tmp_path)
    idx = (out / "sitemap.xml").read_text()
    assert idx.count("sitemap-i18n.xml") == 1 and "sitemap-main.xml" in idx   # (no fighters in this build)
    sm = (out / "sitemap-i18n.xml").read_text()
    for _, es, pt in GROUPS.values():
        assert f"<loc>https://mmapredictor.net{es}</loc>" in sm and f"<loc>https://mmapredictor.net{pt}</loc>" in sm
    assert ('<xhtml:link rel="alternate" hreflang="en" href="https://mmapredictor.net/fights/' + FIGHT + '"/>') in sm
    assert "/es/" not in (out / "sitemap-main.xml").read_text()
    red = (out / "_redirects").read_text()
    assert red.startswith("/data/*  /404.html  404\n")
    assert red.index("/es  /es/predicciones  302") < red.index("/*  /index.html  404")
    assert "/pt  /pt/palpites  302" in red
    import json

    urls = json.loads((tmp_path / "site-indexnow.json").read_text())["urls"]
    assert f"https://mmapredictor.net/es/peleas/{FIGHT}" in urls


def test_second_build_is_clean(tmp_db, tmp_path):
    out = _build(tmp_path)
    seo.build(out, [])
    en = _read(out, GROUPS["event"][0])
    assert _head(en).count('hreflang="es"') == 1
    es = _read(out, GROUPS["event"][1])
    assert _head(es).count('hreflang="es"') == 1 and es.count('<div id="root">') == 1
    assert (out / "sitemap.xml").read_text().count("sitemap-i18n.xml") == 1
    assert (out / "_redirects").read_text().count("/es  /es/predicciones  302") == 1


def test_past_scorecard():
    p = {"slug": "ufc-334", "name": "UFC 334: Gane vs. Hokit", "date": "2026-11-14", "status": "past",
         "summary": {"scored": 2, "winner_hits": 1, "method_hits": 1}, "vs_favourites": {"n": 2, "favourites": 2, "model": 1},
         "results": [{"fight": "Ciryl Gane vs. Josh Hokit", "main": True, "pick": "Ciryl Gane", "p_win": 0.58, "method": "Decision",
                      "actual_winner": "Ciryl Gane", "actual_method": "DEC_U", "outcome": "correct"},
                     {"fight": "A vs. B", "main": False, "pick": "A", "p_win": 0.6, "method": "KO/TKO",
                      "actual_winner": "B", "actual_method": "SUB", "outcome": "wrong"}]}
    es = I.past_page(p, {}, "es")
    assert es.path == "/es/predicciones/ufc-334" and "predicciones vs. resultados" in es.body
    assert "acertaron 1 de 2 ganadores (50%)" in es.intro and "Decisión unánime" in es.body and "Fallo" in es.body
    pt = I.past_page(p, {}, "pt")
    assert "aconteceu no sábado, 14 de novembro de 2026" in pt.intro and "Finalização" in pt.body and "Acertou" in pt.body


def _bonus_file(out: Path) -> None:
    """A BonusCast file for the test card (data/bonuses/espn_1.json), with English reason lines as bonuscast writes them."""
    import json
    d = out / "data" / "bonuses"
    d.mkdir(parents=True, exist_ok=True)
    f1 = {"name": "Charles Oliveira", "fighter_id": "oli"}
    f2 = {"name": "Diego Lopes", "fighter_id": "lop"}
    g1, g2 = {"name": "Jiří Procházka", "fighter_id": "pro"}, {"name": "Navajo Stirling", "fighter_id": "sti"}
    bouts = [{"fighter1": f1, "fighter2": f2, "p_fotn": 0.31, "p_potn": 0.42, "rank_fotn": 1, "rank_potn": 1,
              "potn_lean": f1, "fotn_reason": "Main event and title fight over five rounds",
              "potn_reason": "Finishers: UFC wins by KO or submission - Charles Oliveira 20 of 24, Diego Lopes 5 of 7"},
             {"fighter1": g1, "fighter2": g2, "p_fotn": 0.12, "p_potn": 0.25, "rank_fotn": 2, "rank_potn": 2,
              "potn_lean": g1, "fotn_reason": "High-output matchup: 12.4 significant strikes landed per minute between them",
              "potn_reason": "Navajo Stirling missed weight - not eligible for a bonus"}]
    (d / "espn_1.json").write_text(json.dumps({
        "model": {"name": "BonusCast", "label": "BonusCast 2.5"}, "expected": {"fotn": 1.1, "potn": 2.2}, "bouts": bouts,
        "top_fotn": [{"fight": "Charles Oliveira vs. Diego Lopes", "p": 0.31, "reason": bouts[0]["fotn_reason"]},
                     {"fight": "Jiří Procházka vs. Navajo Stirling", "p": 0.12, "reason": "Some new reason nobody translated"}],
        "top_potn": [{"fight": "Charles Oliveira vs. Diego Lopes", "p": 0.42, "lean": "Charles Oliveira",
                      "reason": bouts[0]["potn_reason"]}]}))


def test_bonus_sections(tmp_db, tmp_path):
    out = _site(tmp_path)
    _bonus_file(out)
    seo.build(out, [])
    es_ev, pt_ev = _text(_read(out, GROUPS["event"][1])), _text(_read(out, GROUPS["event"][2]))
    assert "Bonos de la noche" in es_ev and "Pelea de la Noche" in es_ev and "Actuación de la Noche" in es_ev
    assert "1 de Pelea de la Noche y 2 de Actuación de la Noche" in es_ev
    assert "Charles Oliveira vs. Diego Lopes - 31%: Pelea estelar y por el título a cinco rounds" in es_ev
    assert ("Charles Oliveira vs. Diego Lopes - 42%, sobre todo para Charles Oliveira: Finalizadores: victorias en UFC "
            "por nocaut o sumisión - Charles Oliveira 20 de 24, Diego Lopes 5 de 7") in es_ev
    assert "Jiří Procházka vs. Navajo Stirling - 12%" in es_ev and "nobody translated" not in es_ev   # unknown: left out
    assert "Bônus da noite" in pt_ev and "Luta da Noite" in pt_ev and "Performance da Noite" in pt_ev
    assert "Luta principal e disputa de cinturão em cinco rounds" in pt_ev
    assert "não são dicas de apostas" in pt_ev and "no son consejos de apuestas" in es_ev
    es_f, pt_f = _text(_read(out, f"/es/peleas/jiri-prochazka-vs-navajo-stirling-ufc-335")), \
        _text(_read(out, f"/pt/lutas/jiri-prochazka-vs-navajo-stirling-ufc-335"))
    assert "Probabilidad de bono" in es_f and "Pelea de la Noche: 12% (n.º 2 de 2 peleas de la cartelera)" in es_f
    assert "entre los dos conectan 12,4 golpes significativos por minuto" in es_f
    assert "Navajo Stirling no dio el peso: no puede recibir un bono" in es_f
    assert "Chance de bônus" in pt_f and "Performance da Noite: 25% (2ª de 2), principalmente para Jiří Procházka." in pt_f
    assert "Navajo Stirling não bateu o peso: não pode receber bônus" in pt_f
    for p in (es_ev, pt_ev, es_f, pt_f):
        assert not re.search(r"\b(Fight of the Night|Performance of the Night|Bonus|missed weight|significant strikes)\b", p)
        m = ENGLISH.search(p.replace("MMA Predictor", ""))
        assert not m, m.group(0)


def test_every_bonus_reason_template_is_translated():
    """Every line bonuscast.reason / _reasons can write has a Spanish and a Portuguese version (so a new or changed
    English template fails here instead of silently dropping from the localized pages)."""
    import math
    import pandas as pd
    from ufcpredictor import bonuscast as BC
    nan = math.nan
    base = {"main_event": 0, "title": 0, "five_rounds": 0, "co_main": 0, "slpm_sum": 12.34, "elo_close": 0.05,
            "sty_high_pace": 0, "sty_strikers": 0, "sty_pace": nan, "sty_mixed": 0, "sty_sub_threat": nan,
            "weight_lbs": 265, "bout_order": 1}
    A = {"name": "Ana Uno", "n_fights": 10, "ko_rate": 0.3, "sub_rate": 0.2, "finished_rate": 0.3, "bonuses": 3,
         "att_pm": 12.0, "style": "pressure striker"}
    B = {**A, "name": "Iker Dos", "bonuses": 1, "style": "submission grappler"}
    deb = {**B, "n_fights": 0}
    cases = [("slot", {"main_event": 1, "title": 1, "five_rounds": 1}, A, B), ("slot", {"main_event": 1}, A, B),
             ("slot", {"co_main": 1, "five_rounds": 1}, A, B), ("slot", {"co_main": 1}, A, B),
             ("slot", {"five_rounds": 1}, A, B), ("finishers", {}, A, B), ("durability", {}, A, B), ("pace", {}, A, B),
             ("bonus_history", {}, A, B), ("close", {}, A, B), ("experience", {}, A, deb), ("experience", {}, deb, deb),
             ("style", {"sty_high_pace": 1}, A, B), ("style", {"sty_strikers": 1}, A, B),
             ("style", {"sty_pace": 25.0}, A, B), ("style", {"sty_mixed": 1}, A, B),
             ("style", {"sty_sub_threat": 9.9}, A, B), ("division", {}, A, B), ("division", {"weight_lbs": 125}, A, B)]
    lines = [BC.reason(g, "fotn", pd.Series({**base, **kw}), a, b) for g, kw, a, b in cases]
    assert all(lines), [c for c, x in zip(cases, lines) if not x]
    lines += ["Main-card slot", "Its share comes mostly from the card's expected bonuses - no standout signal",
              "Both fighters missed weight - neither is eligible for a bonus", "Ana Uno missed weight - not eligible for a bonus"]
    for s in lines:
        for lang in ("es", "pt"):
            t = I.bonus_reason(s, lang)
            assert t, (lang, s)
            assert not re.search(r"\b(of|and|the|per|between|fights?|rounds? over|makes?|vs)\b", t), (lang, s, t)
    assert I.bonus_reason("Ana Uno and Iker Dos make the UFC debut", "es") == "Ana Uno e Iker Dos debutan en UFC"
    assert I.bonus_reason("High-output matchup: 12.3 significant strikes landed per minute between them", "pt") == \
        "Confronto de alto volume: juntos, os dois acertam 12,3 golpes significativos por minuto"
