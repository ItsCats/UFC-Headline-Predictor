"""Spanish and Portuguese versions of the event and fight prediction pages (search traffic from Latin America, Spain,
Brazil and Portugal).

Called once from ``seo.build`` after the English pages are written, with the same ``events`` (and their
``page_data`` / ``fight_data``). It writes, next to the English files:

* ``/es/predicciones`` (hub), ``/es/predicciones/<event slug>``, ``/es/peleas/<fight slug>``;
* ``/pt/palpites`` (hub), ``/pt/palpites/<event slug>``, ``/pt/lutas/<fight slug>`` - the same slugs as English;
* event and fight pages carry the BonusCast Fight / Performance of the Night chances when the event has a bonus
  file, with the reason lines rebuilt in the page language (``bonus_reason``);
* past events get a translated "predictions vs results" scorecard (from the page data seo.build wrote), so a
  localized event URL keeps working after fight night, like the English one.

These pages are static: fully translated HTML inside ``#root`` with ``data-static`` that the React app leaves alone
(see frontend/src/main.tsx). Each page has its own ``<html lang>``, canonical URL, Open Graph locale and hreflang
alternates (en / es / pt / x-default); the English event, fight and hub shells get the same alternates. The
localized URLs go into ``sitemap-i18n.xml`` (with xhtml:link alternates), which is added to the sitemap index, and
into the IndexNow list when their content changes. Text is built here, never with system locales.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from . import seo
from .seo import SITE, Page, e, short_name, tidy

LANGS = ("es", "pt")
HTML_LANG = {"es": "es", "pt": "pt-BR"}
HREFLANG = {"en": "en", "es": "es", "pt": "pt"}
OG_LOCALE = {"en": "en_US", "es": "es_ES", "pt": "pt_BR"}
LANG_NAMES = {"en": "English", "es": "Español", "pt": "Português"}
EVENT_DIR = {"en": "/predictions", "es": "/es/predicciones", "pt": "/pt/palpites"}
FIGHT_DIR = {"en": "/fights", "es": "/es/peleas", "pt": "/pt/lutas"}
HUB = EVENT_DIR


def event_path(lang: str, slug: str) -> str:
    return f"{EVENT_DIR[lang]}/{slug}"


def fight_path(lang: str, slug: str) -> str:
    return f"{FIGHT_DIR[lang]}/{slug}"


# --------------------------------------------------------------------------- numbers, dates, places
def num(x: float, lang: str, digits: int = 0) -> str:
    """5819 -> '5819' (es: no separator up to 4 digits, then a non-breaking space) / '5.819' (pt); decimal comma."""
    s = f"{abs(x):,.{digits}f}"
    whole, _, dec = s.partition(".")
    groups = whole.split(",")
    sep = "." if lang == "pt" else (" " if len(whole.replace(",", "")) > 4 else "")
    out = sep.join(groups) + ("," + dec if dec else "")
    return ("-" if x < 0 and out.strip("0,.") else "") + out


def pct(p: float | None, lang: str, digits: int = 0) -> str:
    return "-" if p is None else f"{num(100 * p, lang, digits)}%"


DAYS = {"es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
        "pt": ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]}
MONTHS = {"es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
                 "noviembre", "diciembre"],
          "pt": ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
                 "novembro", "dezembro"]}
TBA = {"es": "fecha por anunciar", "pt": "data a definir"}


def _date(d: str | None) -> date | None:
    try:
        return date.fromisoformat((d or "")[:10])
    except ValueError:
        return None


def nice_date(d: str | None, lang: str, weekday: bool = True) -> str:
    """'sábado, 12 de diciembre de 2026' / 'sábado, 12 de dezembro de 2026' (no system locale involved)."""
    x = _date(d)
    if not x:
        return d or TBA[lang]
    s = f"{x.day} de {MONTHS[lang][x.month - 1]} de {x.year}"
    return f"{DAYS[lang][x.weekday()]}, {s}" if weekday else s


def on_date(d: str | None, lang: str) -> str:
    """The date inside a sentence: 'el sábado, 12 de ...' / 'no sábado, 12 de ...' / 'na sexta-feira, 11 de ...'."""
    x = _date(d)
    if not x:
        return "en una fecha por anunciar" if lang == "es" else "em data a definir"
    if lang == "es":
        return f"el {nice_date(d, lang)}"
    return f"{'no' if x.weekday() >= 5 else 'na'} {nice_date(d, lang)}"


PLACES = {
    "es": {"U.S.": "EE. UU.", "USA": "EE. UU.", "United States": "Estados Unidos", "Canada": "Canadá",
           "Saudi Arabia": "Arabia Saudita", "Qatar": "Catar", "United Arab Emirates": "Emiratos Árabes Unidos",
           "France": "Francia", "Serbia": "Serbia", "Azerbaijan": "Azerbaiyán", "United Kingdom": "Reino Unido",
           "England": "Inglaterra", "Scotland": "Escocia", "Mexico": "México", "Brazil": "Brasil", "Singapore": "Singapur",
           "New Zealand": "Nueva Zelanda", "South Korea": "Corea del Sur", "Russia": "Rusia", "Denmark": "Dinamarca",
           "Sweden": "Suecia", "Czech Republic": "República Checa", "Germany": "Alemania", "Poland": "Polonia",
           "Japan": "Japón", "Netherlands": "Países Bajos", "Croatia": "Croacia", "Ireland": "Irlanda",
           "Philippines": "Filipinas", "Spain": "España", "Italy": "Italia", "Switzerland": "Suiza", "Belgium": "Bélgica",
           "Hungary": "Hungría", "Turkey": "Turquía", "Kazakhstan": "Kazajistán", "Thailand": "Tailandia",
           "New York City": "Nueva York", "Mexico City": "Ciudad de México", "London": "Londres", "Paris": "París",
           "Sao Paulo": "São Paulo", "Riyadh": "Riad", "Belgrade": "Belgrado", "Macau": "Macao", "Ile-de-France": "Isla de Francia",
           "Quebec": "Quebec", "Montreal": "Montreal", "Hamburg": "Hamburgo", "Stockholm": "Estocolmo", "Copenhagen": "Copenhague",
           "Prague": "Praga", "Warsaw": "Varsovia", "Moscow": "Moscú", "Seoul": "Seúl", "Tokyo": "Tokio",
           "New South Wales": "Nueva Gales del Sur", "Western Australia": "Australia Occidental"},
    "pt": {"U.S.": "EUA", "USA": "EUA", "United States": "Estados Unidos", "Australia": "Austrália", "Canada": "Canadá",
           "Saudi Arabia": "Arábia Saudita", "Qatar": "Catar", "United Arab Emirates": "Emirados Árabes Unidos",
           "France": "França", "Serbia": "Sérvia", "Azerbaijan": "Azerbaijão", "United Kingdom": "Reino Unido",
           "England": "Inglaterra", "Scotland": "Escócia", "Mexico": "México", "Brazil": "Brasil", "Singapore": "Singapura",
           "New Zealand": "Nova Zelândia", "South Korea": "Coreia do Sul", "Russia": "Rússia", "Denmark": "Dinamarca",
           "Uruguay": "Uruguai", "Sweden": "Suécia", "Czech Republic": "República Tcheca", "Germany": "Alemanha",
           "Poland": "Polônia", "Japan": "Japão", "Netherlands": "Países Baixos", "Croatia": "Croácia", "Ireland": "Irlanda",
           "Philippines": "Filipinas", "Puerto Rico": "Porto Rico", "Spain": "Espanha", "Italy": "Itália",
           "Switzerland": "Suíça", "Belgium": "Bélgica", "Hungary": "Hungria", "Turkey": "Turquia",
           "Kazakhstan": "Cazaquistão", "Thailand": "Tailândia",
           "New York City": "Nova York", "Mexico City": "Cidade do México", "London": "Londres", "Sao Paulo": "São Paulo",
           "Riyadh": "Riad", "Belgrade": "Belgrado", "Ile-de-France": "Ilha de França", "Hamburg": "Hamburgo",
           "Stockholm": "Estocolmo", "Copenhagen": "Copenhague", "Prague": "Praga", "Warsaw": "Varsóvia",
           "Moscow": "Moscou", "Seoul": "Seul", "Tokyo": "Tóquio", "New South Wales": "Nova Gales do Sul",
           "Western Australia": "Austrália Ocidental", "Distrito Federal": "Distrito Federal"},
}


def place(loc: str | None, lang: str) -> str:
    if not loc:
        return ""
    return ", ".join(PLACES[lang].get(p.strip(), p.strip()) for p in loc.split(","))


def where(loc: str | None, lang: str) -> str:
    """', en Las Vegas, Nevada, EE. UU.' / ', em Las Vegas, Nevada, EUA' (or nothing)."""
    return (f", en {place(loc, lang)}" if lang == "es" else f", em {place(loc, lang)}") if loc else ""


WEIGHT = {
    "es": {"Flyweight": "peso mosca", "Bantamweight": "peso gallo", "Featherweight": "peso pluma",
           "Lightweight": "peso ligero", "Welterweight": "peso wélter", "Middleweight": "peso medio",
           "Light Heavyweight": "peso semipesado", "Heavyweight": "peso pesado",
           "Women's Strawweight": "peso paja femenino", "Women's Flyweight": "peso mosca femenino",
           "Women's Bantamweight": "peso gallo femenino", "Women's Featherweight": "peso pluma femenino",
           "Catch Weight": "peso pactado", "Catchweight": "peso pactado", "Open Weight": "peso abierto"},
    "pt": {"Flyweight": "peso-mosca", "Bantamweight": "peso-galo", "Featherweight": "peso-pena",
           "Lightweight": "peso-leve", "Welterweight": "peso-meio-médio", "Middleweight": "peso-médio",
           "Light Heavyweight": "peso-meio-pesado", "Heavyweight": "peso-pesado",
           "Women's Strawweight": "peso-palha feminino", "Women's Flyweight": "peso-mosca feminino",
           "Women's Bantamweight": "peso-galo feminino", "Women's Featherweight": "peso-pena feminino",
           "Catch Weight": "peso casado", "Catchweight": "peso casado", "Open Weight": "peso aberto"},
}


def weight(wc: str | None, lang: str) -> str:
    return WEIGHT[lang].get((wc or "").strip(), wc or "")


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------- methods, rounds, confidence
METHOD = {"es": {"KO/TKO": "KO/TKO", "Submission": "Sumisión", "Decision": "Decisión", "DEC_U": "Decisión unánime",
                 "DEC_S": "Decisión dividida", "DEC_M": "Decisión mayoritaria", "SUB": "Sumisión"},
          "pt": {"KO/TKO": "KO/TKO", "Submission": "Finalização", "Decision": "Decisão", "DEC_U": "Decisão unânime",
                 "DEC_S": "Decisão dividida", "DEC_M": "Decisão majoritária", "SUB": "Finalização"}}
METHOD_BY = {"es": {"KO/TKO": "por nocaut", "Submission": "por sumisión", "Decision": "por decisión"},
             "pt": {"KO/TKO": "por nocaute", "Submission": "por finalização", "Decision": "por decisão"}}
ORDINAL = {"es": ["primer", "segundo", "tercer", "cuarto", "quinto"],
           "pt": ["primeiro", "segundo", "terceiro", "quarto", "quinto"]}
TIER = {"es": {"Strong": "Alta", "Lean": "Moderada", "Toss-up": "Pareja"},
        "pt": {"Strong": "Alta", "Lean": "Moderada", "Toss-up": "Equilibrada"}}


def method_name(m: str | None, lang: str) -> str:
    return METHOD[lang].get(m or "", m or "-")


def method_by(m: str | None, lang: str) -> str:
    return METHOD_BY[lang].get(m or "", "")


def round_phrase(pick: dict, lang: str) -> str:
    """' en el primer round' / ' no primeiro round' for a finish, '' for a decision."""
    r = (pick.get("round") or {}).get("round")
    if pick.get("method") not in ("KO/TKO", "Submission") or not r:
        return ""
    r = int(r)
    o = ORDINAL[lang][r - 1] if 1 <= r <= 5 else f"{r}.º"
    return f" en el {o} round" if lang == "es" else f" no {o} round"


def how(pick: dict, lang: str) -> str:
    """'por nocaut en el primer round' (or '')."""
    by = method_by(pick.get("method"), lang)
    return f"{by}{round_phrase(pick, lang)}" if by else ""


def conf(p: float | None, lang: str) -> str:
    t = seo.conf_tier(p)
    return TIER[lang].get(t, t)


def loser_of(b: dict) -> str:
    pk = b["pick"]
    return b["fighter2"]["name"] if pk["winner"] == b["fighter1"]["name"] else b["fighter1"]["name"]


def pick_clause(b: dict, lang: str) -> str:
    """What the model forecasts for a bout, to follow 'pronostica' / 'prevê'."""
    pk = b["pick"]
    h = how(pk, lang)
    if lang == "es":
        return (f"una victoria de {pk['winner']} sobre {loser_of(b)} ({pct(pk['p_win'], lang)} de probabilidad)"
                + (f", muy probablemente {h}" if h else ""))
    return (f"vitória de {pk['winner']} sobre {loser_of(b)} ({pct(pk['p_win'], lang)} de chance)"
            + (f", mais provavelmente {h}" if h else ""))


def the_model(lang: str) -> str:
    """'el modelo KnockoutCast 3.0' / 'o modelo KnockoutCast 3.0' (model names are not translated)."""
    m = seo.fight_model()
    base = "el modelo" if lang == "es" else "o modelo"
    return base if m == "the model" else f"{base} {m}"


def accuracy_sentence(f: dict, lang: str) -> str:
    if not f.get("winner"):
        return ("La precisión del modelo se prueba con eventos pasados y se sigue en directo en la página de precisión del modelo."
                if lang == "es" else
                "A precisão do modelo é testada em eventos passados e acompanhada ao vivo na página de precisão do modelo.")
    yrs = f.get("years") or []
    span = f" ({yrs[0]}-{yrs[1]})" if len(yrs) == 2 else ""
    n = num(f.get("n_bouts") or 0, lang)
    if lang == "es":
        return (f"Probado con {n} peleas pasadas de UFC{span} que no se usaron para entrenarlo, el modelo acertó el ganador "
                f"el {pct(f['winner'], lang)} de las veces, y el ganador junto con el método (KO/TKO, sumisión o decisión) "
                f"el {pct(f['exact'], lang)} de las veces. Las MMA son impredecibles: incluso sus pronósticos más seguros "
                f"fallan con frecuencia.")
    return (f"Testado em {n} lutas passadas do UFC{span} que não foram usadas no treinamento, o modelo acertou o vencedor "
            f"em {pct(f['winner'], lang)} das vezes, e o vencedor junto com o método (nocaute, finalização ou decisão) em "
            f"{pct(f['exact'], lang)} das vezes. O MMA é imprevisível: até os palpites mais confiantes erram com frequência.")


# --------------------------------------------------------------------------- "why this pick" factors
# key: (English label as in fight_picks.FACTORS, Spanish, Portuguese)
FACTORS: dict[str, tuple[str, str, str]] = {
    "elo": ("Elo rating", "Rating Elo", "Rating Elo"),
    "elo_peak": ("Best Elo reached", "Mejor Elo alcanzado", "Melhor Elo alcançado"),
    "experience": ("UFC experience", "Experiencia en UFC", "Experiência no UFC"),
    "win_rate": ("UFC win rate", "Porcentaje de victorias en UFC", "Aproveitamento no UFC"),
    "streak": ("Current streak", "Racha actual", "Sequência atual"),
    "form": ("Recent form", "Forma reciente", "Momento recente"),
    "opp_quality": ("Quality of recent opponents", "Nivel de los rivales recientes", "Nível dos adversários recentes"),
    "power": ("Knockout power", "Poder de nocaut", "Poder de nocaute"),
    "chin": ("Durability", "Resistencia", "Resistência"),
    "power_vs_chin": ("Power vs. durability match-up", "Pegada contra resistencia", "Poder de nocaute contra resistência"),
    "subs": ("Submission threat", "Amenaza de sumisión", "Ameaça de finalização"),
    "output": ("Striking output", "Volumen de golpeo", "Volume de golpes"),
    "absorbed": ("Strikes absorbed", "Golpes recibidos", "Golpes sofridos"),
    "accuracy": ("Striking accuracy", "Precisión de golpeo", "Precisão dos golpes"),
    "defence": ("Striking defence", "Defensa de golpes", "Defesa de golpes"),
    "takedowns": ("Takedown offence", "Ataque de derribos", "Ataque de quedas"),
    "td_defence": ("Takedown defence", "Defensa de derribos", "Defesa de quedas"),
    "cardio": ("Cardio (late-round output)", "Cardio (ritmo en los últimos rounds)", "Cardio (ritmo nos rounds finais)"),
    "distance": ("Goes the distance", "Peleas que llegan a la decisión", "Lutas que vão para a decisão"),
    "control": ("Control time", "Tiempo de control", "Tempo de controle"),
    "ko_durability": ("Durability vs knockouts", "Resistencia a los nocauts", "Resistência a nocautes"),
    "sub_defence": ("Submission defence", "Defensa de sumisiones", "Defesa de finalizações"),
    "strike_mix": ("Where the strikes land", "Dónde conectan los golpes", "Onde os golpes acertam"),
    "strike_diff": ("Strike differential", "Diferencial de golpes", "Saldo de golpes"),
    "fast_start": ("Fast starts (round-1 finishes)", "Arranques rápidos (finalizaciones en el primer round)",
                   "Começo forte (vitórias no primeiro round)"),
    "last_fight": ("Last result", "Último resultado", "Último resultado"),
    "dwcs": ("Contender Series graduate", "Llegó por el Contender Series", "Veio do Contender Series"),
    "replacement": ("Short-notice replacement", "Reemplazo de último momento", "Substituto de última hora"),
    "age": ("Age", "Edad", "Idade"),
    "reach": ("Reach", "Alcance", "Envergadura"),
    "height": ("Height", "Estatura", "Altura"),
    "stance": ("Stance", "Guardia", "Base"),
    "activity": ("Activity / ring rust", "Actividad / inactividad", "Atividade / tempo parado"),
    "ranking": ("Official ranking", "Ranking oficial", "Ranking oficial"),
    "big_fights": ("Title & main-event experience", "Experiencia en peleas por el título y estelares",
                   "Experiência em disputas de cinturão e lutas principais"),
    "home": ("Home crowd", "Público local", "Torcida local"),
    "h2h": ("Previous meeting", "Enfrentamiento previo", "Confronto anterior"),
    "weight_move": ("Weight-class move", "Cambio de categoría", "Mudança de categoria"),
    "pre_ufc": ("Record before the UFC", "Récord antes de UFC", "Cartel antes do UFC"),
    "adjusted": ("Opponent-adjusted stats", "Estadísticas ajustadas por rival", "Estatísticas ajustadas pelo adversário"),
    "glicko": ("Rating certainty", "Fiabilidad del rating", "Confiabilidade do rating"),
    "wider_mma": ("Record across all of MMA", "Récord en todo el MMA", "Cartel em todo o MMA"),
    "past_rating": ("Rating from earlier fights", "Rating de peleas anteriores", "Rating das lutas anteriores"),
    "market": ("Betting favourite", "Favorito en las apuestas", "Favorito nas casas de apostas"),
}
_KEY_OF_LABEL = {v[0]: k for k, v in FACTORS.items()}


def factor_label(x: dict, lang: str) -> str:
    k = x.get("key") or _KEY_OF_LABEL.get(x.get("label") or "")
    if k in FACTORS:
        return FACTORS[k][1 if lang == "es" else 2]
    return x.get("label") or ""


def factor_lower(x: dict, lang: str) -> str:
    """The label inside a sentence ('rating Elo', 'edad')."""
    s = factor_label(x, lang)
    return s[:1].lower() + s[1:]


# value phrases in factor details (fight_picks._fmt and the unit texts), longest first
_DETAIL = {
    "es": [
        (r"Not enough data for either fighter\.", "No hay datos suficientes de ninguno de los dos."),
        (r"A pick'em: neither fighter is the betting favourite", "Pelea pareja en las apuestas: ninguno de los dos es favorito"),
        (r"^(.*) is the betting favourite$", r"\1 es el favorito en las apuestas"),
        (r"^(.*) rates higher on earlier fights: .*$",
         r"\1 tiene mejor rating por sus peleas anteriores: los resultados, qué tan claras fueron y quién era favorito en ellas."),
        (r"^(.*) has the stronger record counting fights outside the UFC too\.$",
         r"\1 tiene mejor récord si se cuentan también las peleas fuera de UFC."),
        (r"won (\d+) in a row", lambda m: f"{m[1]} victoria{'s' if m[1] != '1' else ''} seguida{'s' if m[1] != '1' else ''}"),
        (r"lost (\d+) in a row", lambda m: f"{m[1]} derrota{'s' if m[1] != '1' else ''} seguida{'s' if m[1] != '1' else ''}"),
        (r"no streak", "sin racha"),
        (r"original booking", "rival original"),
        (r"stepped in on (\d+) days' notice", r"aceptó la pelea con \1 días de aviso"),
        (r"stepped in on short notice", "aceptó la pelea con poco tiempo de aviso"),
        (r"(\d+) months out", r"\1 meses sin pelear"),
        (r"(\d+) days out", r"\1 días sin pelear"),
        (r"draw / no contest last time", "empate o sin resultado en su última pelea"),
        (r"won last fight", "ganó su última pelea"),
        (r"lost last fight", "perdió su última pelea"),
        (r"same division", "misma categoría"),
        (r"\bup (\d+) lb", r"sube \1 lb"),
        (r"\bdown (\d+) lb", r"baja \1 lb"),
        (r" strikes / min \(landed minus absorbed\)", " golpes / min (conectados menos recibidos)"),
        (r" previous wins? over this opponent", " victoria(s) previa(s) sobre este rival"),
        (r" of fights won by KO", " de peleas ganadas por nocaut"),
        (r" of fights lost by stoppage", " de peleas perdidas antes del límite"),
        (r" of fights lost by KO", " de peleas perdidas por nocaut"),
        (r" of fights lost by submission", " de peleas perdidas por sumisión"),
        (r" of fights won in round 1", " de peleas ganadas en el primer round"),
        (r" of strikes at distance", " de golpes a distancia"),
        (r" of early-round pace", " del ritmo de los primeros rounds"),
        (r" sub attempts / 15 min", " intentos de sumisión / 15 min"),
        (r" strikes landed / min", " golpes conectados / min"),
        (r" absorbed / min", " recibidos / min"),
        (r" takedowns / 15 min", " derribos / 15 min"),
        (r" min average fight", " min de duración media por pelea"),
        (r" min control / 15 min", " min de control / 15 min"),
        (r" avg opponent Elo", " de Elo medio de los rivales"),
        (r" pre-UFC win rate", " de victorias antes de UFC"),
        (r" wins? in last 5", lambda m: " victorias en las últimas 5" if m[0].startswith(" wins") else " victoria en las últimas 5"),
        (r" UFC fights?", lambda m: " peleas en UFC" if m[0].endswith("s") else " pelea en UFC"),
        (r" title fights?", lambda m: " peleas por el título" if m[0].endswith("s") else " pelea por el título"),
        (r" KO rate", " de victorias por nocaut"),
        (r" years\b", " años"),
        (r"(\d) in\b", r"\1 pulg."),
        (r"\bsouthpaw\b", "zurdo"), (r"\borthodox\b", "ortodoxo"),
        (r"\bat home\b", "en casa"), (r"^away$", "fuera de casa"),
        (r"\bchampion\b", "campeón"), (r"\bunranked\b", "sin ranking"),
        (r"^yes$", "sí"), (r"^no$", "no"),
    ],
    "pt": [
        (r"Not enough data for either fighter\.", "Não há dados suficientes de nenhum dos dois lutadores."),
        (r"A pick'em: neither fighter is the betting favourite", "Luta equilibrada nas apostas: nenhum dos dois é favorito"),
        (r"^(.*) is the betting favourite$", r"\1 é o favorito nas casas de apostas"),
        (r"^(.*) rates higher on earlier fights: .*$",
         r"\1 tem rating melhor pelas lutas anteriores: os resultados, o quanto foram claras e quem era favorito nelas."),
        (r"^(.*) has the stronger record counting fights outside the UFC too\.$",
         r"\1 tem o melhor cartel contando também as lutas fora do UFC."),
        (r"won (\d+) in a row", lambda m: f"{m[1]} vitória{'s' if m[1] != '1' else ''} seguida{'s' if m[1] != '1' else ''}"),
        (r"lost (\d+) in a row", lambda m: f"{m[1]} derrota{'s' if m[1] != '1' else ''} seguida{'s' if m[1] != '1' else ''}"),
        (r"no streak", "sem sequência"),
        (r"original booking", "adversário original"),
        (r"stepped in on (\d+) days' notice", r"aceitou a luta com \1 dias de antecedência"),
        (r"stepped in on short notice", "aceitou a luta em cima da hora"),
        (r"(\d+) months out", r"\1 meses parado"),
        (r"(\d+) days out", r"\1 dias parado"),
        (r"draw / no contest last time", "empate ou luta sem resultado na última vez"),
        (r"won last fight", "venceu a última luta"),
        (r"lost last fight", "perdeu a última luta"),
        (r"same division", "mesma categoria"),
        (r"\bup (\d+) lb", r"sobe \1 lb"),
        (r"\bdown (\d+) lb", r"desce \1 lb"),
        (r" strikes / min \(landed minus absorbed\)", " golpes / min (acertados menos sofridos)"),
        (r" previous wins? over this opponent", " vitória(s) anterior(es) sobre este adversário"),
        (r" of fights won by KO", " das lutas vencidas por nocaute"),
        (r" of fights lost by stoppage", " das lutas perdidas por interrupção"),
        (r" of fights lost by KO", " das lutas perdidas por nocaute"),
        (r" of fights lost by submission", " das lutas perdidas por finalização"),
        (r" of fights won in round 1", " das lutas vencidas no primeiro round"),
        (r" of strikes at distance", " dos golpes à distância"),
        (r" of early-round pace", " do ritmo dos primeiros rounds"),
        (r" sub attempts / 15 min", " tentativas de finalização / 15 min"),
        (r" strikes landed / min", " golpes acertados / min"),
        (r" absorbed / min", " sofridos / min"),
        (r" takedowns / 15 min", " quedas / 15 min"),
        (r" min average fight", " min de duração média por luta"),
        (r" min control / 15 min", " min de controle / 15 min"),
        (r" avg opponent Elo", " de Elo médio dos adversários"),
        (r" pre-UFC win rate", " de vitórias antes do UFC"),
        (r" wins? in last 5", lambda m: " vitórias nas últimas 5" if m[0].startswith(" wins") else " vitória nas últimas 5"),
        (r" UFC fights?", lambda m: " lutas no UFC" if m[0].endswith("s") else " luta no UFC"),
        (r" title fights?", lambda m: " disputas de cinturão" if m[0].endswith("s") else " disputa de cinturão"),
        (r" KO rate", " de vitórias por nocaute"),
        (r" years\b", " anos"),
        (r"(\d) in\b", r"\1 pol."),
        (r"\bsouthpaw\b", "canhoto"), (r"\borthodox\b", "destro"),
        (r"\bat home\b", "em casa"), (r"^away$", "fora de casa"),
        (r"\bchampion\b", "campeão"), (r"\bunranked\b", "sem ranking"),
        (r"^yes$", "sim"), (r"^no$", "não"),
    ],
}


def _numbers(s: str, lang: str) -> str:
    """English number formatting inside a value -> local ('3.95' -> '3,95', '1,612' -> '1612' / '1.612')."""
    def fix(m: re.Match) -> str:
        t = m.group(0)
        whole, _, dec = t.partition(".")
        digits = whole.replace(",", "")
        try:
            v = float(digits + ("." + dec if dec else ""))
        except ValueError:
            return t
        return num(v, lang, len(dec))
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+", fix, s)


def _value(v: str, lang: str) -> str:
    for pat, rep in _DETAIL[lang]:
        v = re.sub(pat, rep, v)
    return _numbers(v, lang)


def factor_detail(detail: str, names: tuple[str, str], lang: str) -> str:
    """'Diego Lopes: 31.6 years · Charles Oliveira: 37.1 years' -> '... 31,6 años · ... 37,1 años'. Fighter names are kept."""
    out = []
    for part in (detail or "").split(" · "):
        nm = next((n for n in names if n and part.startswith(n + ": ")), None)
        out.append(f"{nm}: {_value(part[len(nm) + 2:], lang)}" if nm else _value(part, lang))
    return " · ".join(out)


def join_words(xs: list[str], lang: str) -> str:
    if len(xs) <= 1:
        return "".join(xs)
    last = " y " if lang == "es" else " e "
    if lang == "es" and xs[-1][:1].lower() in "i" and not xs[-1].lower().startswith(("hi", "ia", "ie", "io", "iu")):
        last = " e "
    return ", ".join(xs[:-1]) + last + xs[-1]


def why_summary(b: dict, lang: str) -> str | None:
    """The 'why' summary in the page language, from the factors (the English one is not translated word by word)."""
    why = b.get("why") or {}
    ups, downs = why.get("factors_for") or [], why.get("factors_against") or []
    if not why:
        return None
    w, lo = b["pick"]["winner"], loser_of(b)
    if not ups:
        return (f"Casi una moneda al aire: ningún factor favorece claramente a {w}." if lang == "es" else
                f"Praticamente cara ou coroa: nenhum fator favorece claramente {w}.")
    lead = join_words([factor_lower(x, lang) for x in ups[:3]], lang)
    if lang == "es":
        s = f"Lo que más pesa a favor de {w}: {lead}."
        if downs:
            s += f" El mejor argumento de {lo}: {factor_lower(downs[0], lang)}."
        return s
    s = f"O que mais pesa a favor de {w}: {lead}."
    if downs:
        s += f" O melhor argumento de {lo}: {factor_lower(downs[0], lang)}."
    return s


# --------------------------------------------------------------------------- fixed text
T: dict[str, dict[str, str]] = {
    "es": {
        "note": "Solo predicciones, no son consejos de apuestas.",
        "disclaimer": ("Solo predicciones, no son consejos de apuestas. Son estimaciones estadísticas a partir de datos "
                       "históricos de UFC: a menudo fallan y no son información privilegiada. MMA Predictor es un proyecto "
                       "independiente, sin relación con UFC."),
        "hub_nav": "Predicciones UFC", "accuracy_nav": "Precisión del modelo (en inglés)",
        "privacy": "Privacidad", "terms": "Términos", "in_en": "(en inglés)",
        "interactive": "Versión interactiva en inglés", "faq": "Preguntas frecuentes",
        "lang_nav": "Idioma", "main_tag": " (pelea estelar)",
        "th_fight": "Pelea", "th_pick": "Pronóstico", "th_win": "% de victoria", "th_conf": "Confianza",
        "th_method": "Método", "th_round": "Round",
        "th_pairing": "Emparejamiento", "th_div": "Categoría", "th_chance": "Probabilidad de ser la pelea estelar",
        "fight_h2": "Pronóstico de la pelea", "row_pick": "Ganador previsto", "row_method": "Método más probable",
        "why_h2": "Por qué este pronóstico", "others_h2": "Otras predicciones de UFC",
        "upcoming_h2": "Próximos eventos", "past_h2": "Predicciones anteriores frente a resultados",
        "changes_h2": "Cambios de pronóstico",
        "changes_p": "Los pronósticos se recalculan cada día; estos cambiaron desde su primera publicación:",
        "disagree_h2": "Donde el modelo no coincide con el favorito de las apuestas",
        "disagree_p": ("Históricamente, el modelo acierta menos de la mitad de las veces cuando contradice al favorito: "
                       "estos son sus pronósticos más arriesgados:"),
        "th_model_pick": "Pronóstico del modelo", "th_result": "Resultado", "th_hit": "¿Acierto?",
        "correct": "Acierto", "wrong": "Fallo", "pending": "Pendiente", "draw / no contest": "Empate / sin resultado",
        "cancelled or changed": "Cancelada o cambiada", "draw": "Empate",
        "all_hub": "Todas las predicciones de UFC", "breadcrumb": "Predicciones UFC",
    },
    "pt": {
        "note": "Apenas previsões, não são dicas de apostas.",
        "disclaimer": ("Apenas previsões, não são dicas de apostas. São estimativas estatísticas feitas com dados "
                       "históricos do UFC: muitas vezes erram e não são informação privilegiada. O MMA Predictor é um "
                       "projeto independente, sem vínculo com o UFC."),
        "hub_nav": "Palpites UFC", "accuracy_nav": "Precisão do modelo (em inglês)",
        "privacy": "Privacidade", "terms": "Termos", "in_en": "(em inglês)",
        "interactive": "Versão interativa em inglês", "faq": "Perguntas frequentes",
        "lang_nav": "Idioma", "main_tag": " (luta principal)",
        "th_fight": "Luta", "th_pick": "Palpite", "th_win": "% de vitória", "th_conf": "Confiança",
        "th_method": "Método", "th_round": "Round",
        "th_pairing": "Confronto", "th_div": "Categoria", "th_chance": "Chance de ser a luta principal",
        "fight_h2": "Palpite da luta", "row_pick": "Vencedor previsto", "row_method": "Método mais provável",
        "why_h2": "Por que este palpite", "others_h2": "Outros palpites do UFC",
        "upcoming_h2": "Próximos eventos", "past_h2": "Palpites anteriores x resultados",
        "changes_h2": "Mudanças de palpite",
        "changes_p": "Os palpites são recalculados todos os dias; estes mudaram desde a primeira publicação:",
        "disagree_h2": "Onde o modelo discorda do favorito das casas de apostas",
        "disagree_p": ("Historicamente, o modelo acerta menos da metade das vezes quando discorda do favorito: estes são "
                       "os seus palpites mais ousados:"),
        "th_model_pick": "Palpite do modelo", "th_result": "Resultado", "th_hit": "Acertou?",
        "correct": "Acertou", "wrong": "Errou", "pending": "Pendente", "draw / no contest": "Empate / sem resultado",
        "cancelled or changed": "Cancelada ou alterada", "draw": "Empate",
        "all_hub": "Todos os palpites do UFC", "breadcrumb": "Palpites UFC",
    },
}


def vs(a: str, b: str, lang: str, title: bool = False) -> str:
    """'A vs. B' ('A x B' in Portuguese titles, as Brazilian media write it)."""
    return f"{a} x {b}" if (lang == "pt" and title) else f"{a} vs. {b}"


# --------------------------------------------------------------------------- page frame
class LocalizedPage(Page):
    def __init__(self, lang: str, alts: dict[str, str], *args: Any, intro: str = "", **kw: Any):
        super().__init__(*args, **kw)
        self.lang, self.alts = lang, alts   # alts: {"en": path, "es": path, "pt": path}
        self.intro = intro                  # plain text, for the hub's list


def switcher(lang: str, alts: dict[str, str]) -> str:
    items = []
    for lg in ("en", "es", "pt"):
        if lg == lang:
            items.append(f'<span aria-current="page" title="{LANG_NAMES[lg]}">{lg.upper()}</span>')
        elif alts.get(lg):
            items.append(f'<a href="{e(alts[lg])}" hreflang="{HREFLANG[lg]}" lang="{HTML_LANG.get(lg, lg)}" '
                         f'title="{LANG_NAMES[lg]}">{lg.upper()}</a>')
    return f'<nav class="pre-lang" aria-label="{T[lang]["lang_nav"]} / Language">{"".join(items)}</nav>'


def wrap(inner: str, lang: str, alts: dict[str, str]) -> str:
    t = T[lang]
    top = (f'<header class="pre-top"><a class="pre-brand" href="{HUB[lang]}">{SITE}</a>{switcher(lang, alts)}</header>'
           f'<nav class="pre-nav" aria-label="{"Sitio" if lang == "es" else "Site"}"><a href="{HUB[lang]}">{e(t["hub_nav"])}</a> · '
           f'<a href="{e(alts["en"])}" hreflang="en">{e(t["interactive"])}</a> · <a href="/model" hreflang="en">'
           f'{e(t["accuracy_nav"])}</a></nav>')
    foot = (f'<footer class="pre-foot"><p>{e(t["disclaimer"])}</p><p><a href="/privacy" hreflang="en">{e(t["privacy"])}</a> · '
            f'<a href="/terms" hreflang="en">{e(t["terms"])}</a> · <a href="/" hreflang="en">MMA Predictor {e(t["in_en"])}</a></p></footer>')
    return f'<div class="prerender pre-static" data-static="{lang}">{top}<main class="pre-main">{inner}</main>{foot}</div>'


def note(lang: str) -> str:
    return f'<p class="pre-note">{e(T[lang]["note"])}</p>'


def faq_html(faq: list[dict], lang: str) -> str:
    if not faq:
        return ""
    return f"<section><h2>{e(T[lang]['faq'])}</h2>" + "".join(f"<h3>{e(q['q'])}</h3><p>{e(q['a'])}</p>" for q in faq) + "</section>"


def cta(lang: str, en_path: str, extra: str = "") -> str:
    return (f'<p class="pre-cta"><a href="{e(en_path)}" hreflang="en">{e(T[lang]["interactive"])}</a>{extra}</p>')


def breadcrumbs(*items: tuple[str, str]) -> dict:
    return seo.breadcrumbs(*items)


def describe(s: str) -> str:
    return (s[:155].rsplit(" ", 1)[0] + "...") if len(s) > 158 else s


def utc(s: str | None) -> str:
    return (s or "").replace("T", " ").replace("Z", "")


# --------------------------------------------------------------------------- BonusCast (fight-night bonuses)
# The bonus file (data/bonuses/<event>.json) has English reason lines from a fixed set of templates
# (bonuscast.reason / _reasons and the missed-weight rule). Each is rebuilt here in the page language; a line that
# matches no template is left out rather than shown in English.
AWARD = {"es": ("Pelea de la Noche", "Actuación de la Noche"), "pt": ("Luta da Noite", "Performance da Noite")}
STYLE = {"es": {"striker": "golpeador", "pressure striker": "golpeador de presión", "counter striker": "contragolpeador",
                "wrestler": "luchador de derribos", "submission grappler": "especialista en sumisiones"},
         "pt": {"striker": "trocador", "pressure striker": "trocador de pressão", "counter striker": "contra-atacador",
                "wrestler": "wrestler", "submission grappler": "especialista em finalizações"}}
_NUM_WORD = {"es": {"five": "cinco", "three": "tres"}, "pt": {"five": "cinco", "three": "três"}}


def _style(s: str, lang: str) -> str:
    return STYLE[lang].get(s, s)


def _of(s: str) -> str:
    return re.sub(r"(\d+) of (\d+)", r"\1 de \2", s)


def _debut(m: re.Match, lang: str) -> str:
    names = m[1].split(" and ")
    if lang == "es":
        return f"{join_words(names, lang)} {'debutan' if len(names) > 1 else 'debuta'} en UFC"
    return f"{join_words(names, lang)} {'estreiam' if len(names) > 1 else 'estreia'} no UFC"


_BONUS_REASON: dict[str, list[tuple[str, Any]]] = {
    "es": [
        (r"Main event( and title fight)? over (five|three) rounds",
         lambda m: f"Pelea estelar{' y por el título' if m[1] else ''} a {_NUM_WORD['es'][m[2]]} rounds"),
        (r"Co-main event(, five rounds)?", lambda m: "Pelea coestelar" + (", a cinco rounds" if m[1] else "")),
        (r"Five-round fight", "Pelea a cinco rounds"),
        (r"Finishers: UFC wins by KO or submission - (.+)",
         lambda m: "Finalizadores: victorias en UFC por nocaut o sumisión - " + _of(m[1])),
        (r"(.+) has been finished in (\d+) of (\d+) UFC fights", r"\1 perdió antes del límite \2 de sus \3 peleas en UFC"),
        (r"High-output matchup: ([\d.]+) significant strikes landed per minute between them",
         r"Combate de alto volumen: entre los dos conectan \1 golpes significativos por minuto"),
        (r"Earlier fight-night bonuses: (.+)", r"Bonos de la noche ganados antes: \1"),
        (r"Evenly matched by Elo rating", "Rivales parejos según el rating Elo"),
        (r"(.+) makes? the UFC debut", lambda m: _debut(m, "es")),
        (r"Two high-volume strikers: (.+) and (.+) throw (\d+) and (\d+) significant strikes a minute",
         lambda m: f"Dos golpeadores de alto volumen: {join_words([m[1], m[2]], 'es')} lanzan {m[3]} y {m[4]} "
                   f"golpes significativos por minuto"),
        (r"Striker vs striker: (.+) and (.+) both do most of their work on the feet",
         lambda m: f"Golpeador contra golpeador: {join_words([m[1], m[2]], 'es')} hacen casi todo su trabajo de pie"),
        (r"High-volume styles: (\d+) significant strikes thrown per minute between them",
         r"Estilos de alto volumen: entre los dos lanzan \1 golpes significativos por minuto"),
        (r"Striker vs grappler: (.+) \(([a-z ]+)\) against (.+) \(([a-z ]+)\)",
         lambda m: f"Golpeador contra especialista en el suelo: {m[1]} ({_style(m[2], 'es')}) frente a {m[3]} "
                   f"({_style(m[4], 'es')})"),
        (r"Submission threats: ([\d.]+) submission attempts per 15 minutes between them",
         r"Amenaza de sumisión: entre los dos suman \1 intentos de sumisión cada 15 minutos"),
        (r"Heavier division: the big weight classes finish fights more often",
         "Categoría pesada: en las categorías de más peso las peleas terminan antes del límite más a menudo"),
        (r"Lighter division: fast-paced fights go the distance more often",
         "Categoría ligera: peleas de ritmo alto que llegan más a menudo a la decisión"),
        (r"Main-card slot", "Pelea de la cartelera principal"),
        (r"Its share comes mostly from the card's expected bonuses - no standout signal",
         "Su probabilidad viene sobre todo de los bonos esperados en la cartelera, sin una señal destacada"),
        (r"Both fighters missed weight - neither is eligible for a bonus",
         "Los dos peleadores no dieron el peso: ninguno puede recibir un bono"),
        (r"(.+) missed weight - not eligible for a bonus", r"\1 no dio el peso: no puede recibir un bono"),
    ],
    "pt": [
        (r"Main event( and title fight)? over (five|three) rounds",
         lambda m: f"Luta principal{' e disputa de cinturão' if m[1] else ''} em {_NUM_WORD['pt'][m[2]]} rounds"),
        (r"Co-main event(, five rounds)?", lambda m: "Luta coprincipal" + (", em cinco rounds" if m[1] else "")),
        (r"Five-round fight", "Luta de cinco rounds"),
        (r"Finishers: UFC wins by KO or submission - (.+)",
         lambda m: "Finalizadores: vitórias no UFC por nocaute ou finalização - " + _of(m[1])),
        (r"(.+) has been finished in (\d+) of (\d+) UFC fights", r"\1 perdeu antes do fim \2 de suas \3 lutas no UFC"),
        (r"High-output matchup: ([\d.]+) significant strikes landed per minute between them",
         r"Confronto de alto volume: juntos, os dois acertam \1 golpes significativos por minuto"),
        (r"Earlier fight-night bonuses: (.+)", r"Bônus da noite já conquistados: \1"),
        (r"Evenly matched by Elo rating", "Adversários equilibrados pelo rating Elo"),
        (r"(.+) makes? the UFC debut", lambda m: _debut(m, "pt")),
        (r"Two high-volume strikers: (.+) and (.+) throw (\d+) and (\d+) significant strikes a minute",
         lambda m: f"Dois trocadores de alto volume: {m[1]} e {m[2]} lançam {m[3]} e {m[4]} golpes significativos por minuto"),
        (r"Striker vs striker: (.+) and (.+) both do most of their work on the feet",
         r"Trocador contra trocador: \1 e \2 fazem quase todo o trabalho em pé"),
        (r"High-volume styles: (\d+) significant strikes thrown per minute between them",
         r"Estilos de alto volume: juntos, os dois lançam \1 golpes significativos por minuto"),
        (r"Striker vs grappler: (.+) \(([a-z ]+)\) against (.+) \(([a-z ]+)\)",
         lambda m: f"Trocador contra especialista no chão: {m[1]} ({_style(m[2], 'pt')}) contra {m[3]} ({_style(m[4], 'pt')})"),
        (r"Submission threats: ([\d.]+) submission attempts per 15 minutes between them",
         r"Ameaça de finalização: juntos, os dois somam \1 tentativas de finalização a cada 15 minutos"),
        (r"Heavier division: the big weight classes finish fights more often",
         "Categoria pesada: nas categorias mais pesadas as lutas terminam antes do tempo com mais frequência"),
        (r"Lighter division: fast-paced fights go the distance more often",
         "Categoria leve: lutas de ritmo alto que vão mais vezes para a decisão"),
        (r"Main-card slot", "Luta do card principal"),
        (r"Its share comes mostly from the card's expected bonuses - no standout signal",
         "A chance vem principalmente dos bônus esperados no card, sem um sinal de destaque"),
        (r"Both fighters missed weight - neither is eligible for a bonus",
         "Os dois lutadores não bateram o peso: nenhum pode receber bônus"),
        (r"(.+) missed weight - not eligible for a bonus", r"\1 não bateu o peso: não pode receber bônus"),
    ],
}


def round_history_html(rows: list[dict] | None, lang: str) -> str:
    """Fight page: each fighter's UFC finishes by round (seo.round_history_rows), in the page language."""
    if not rows:
        return ""
    es = lang == "es"
    meth = {"KO/TKO": "nocaut" if es else "nocaute", "SUB": "sumisión" if es else "finalização"}

    def rounds(d: dict) -> str:
        return ", ".join(f"{'round' if es else 'round'} {k}: {d[k]}" for k in sorted(d, key=int))

    items = []
    for r in rows:
        won = [f"{sum(r['won'][m].values())} por {meth[m]}" + (f" ({rounds(r['won'][m])})" if r["won"][m] else "")
               for m in ("KO/TKO", "SUB")]
        won.append(f"{r['dec_won']} por {'decisión' if es else 'decisão'}")
        lost = [f"{sum(r['lost'][m].values())} por {meth[m]} ({rounds(r['lost'][m])})" for m in ("KO/TKO", "SUB") if r["lost"][m]]
        if es:
            items.append(f"{r['name']} - victorias en UFC: {'; '.join(won)}. Perdió antes del límite: "
                         f"{'; '.join(lost) if lost else 'nunca'} (en {r['fights']} peleas en UFC).")
        else:
            items.append(f"{r['name']} - vitórias no UFC: {'; '.join(won)}. Perdeu antes do fim: "
                         f"{'; '.join(lost) if lost else 'nunca'} (em {r['fights']} lutas no UFC).")
    if es:
        h2, p = ("Historial de finalizaciones por round",
                 "Cómo han terminado las peleas en UFC de cada peleador, por round. Es solo contexto: cerca de la mitad "
                 "de las finalizaciones en UFC llegan en el primer round, y el pronóstico de round del modelo usa este "
                 "historial junto con esa tasa general.")
    else:
        h2, p = ("Histórico de finalizações por round",
                 "Como terminaram as lutas de cada lutador no UFC, por round. É só contexto: cerca de metade das lutas "
                 "do UFC que terminam antes do tempo acabam no primeiro round, e o palpite de round do modelo usa esse "
                 "histórico junto com essa taxa geral.")
    return f"<h2>{e(h2)}</h2><p>{e(p)}</p><ul>" + "".join(f"<li>{e(x)}</li>" for x in items) + "</ul>"


def bonus_reason(s: str | None, lang: str) -> str | None:
    """An English BonusCast reason line in the page language, or None when it matches no known template."""
    s = (s or "").strip()
    for pat, rep in _BONUS_REASON[lang]:
        m = re.fullmatch(pat, s)
        if m:
            return _numbers(rep(m) if callable(rep) else m.expand(rep), lang)
    return None


def _fight_label(fight: str, lang: str) -> str:
    parts = fight.split(" vs. ")
    return vs(parts[0], parts[1], lang) if len(parts) == 2 else fight


def bonus_section_html(bp: dict | None, lang: str) -> str:
    """Event page: the fights most likely to earn Fight / Performance of the Night (the English page's "Bonus picks")."""
    if not bp or not bp.get("bouts"):
        return ""
    fo, po = AWARD[lang]
    ex = bp.get("expected") or {}
    nf, np_ = max(1, round(ex.get("fotn") or 1)), max(1, round(ex.get("potn") or 2))
    model = (bp.get("model") or {}).get("label") or "BonusCast"

    def line(x: dict, potn: bool) -> str:
        s = f"{_fight_label(x['fight'], lang)} - {pct(x['p'], lang)}"
        if potn and x.get("lean"):
            s += f", sobre todo para {x['lean']}" if lang == "es" else f", principalmente para {x['lean']}"
        r = bonus_reason(x.get("reason"), lang)
        return tidy(s + (f": {r}" if r else ""))

    if lang == "es":
        h2 = "Bonos de la noche"
        intro = (f"{model} estima la probabilidad de que cada pelea reciba un bono de la noche. Premios esperados en una "
                 f"cartelera como esta: {nf} de {fo} y {np_} de {po}. {T[lang]['note']}")
    else:
        h2 = "Bônus da noite"
        intro = (f"{model} estima a chance de cada luta receber um bônus da noite. Prêmios esperados num card como este: "
                 f"{nf} de {fo} e {np_} de {po}. {T[lang]['note']}")
    return (f"<h2>{e(h2)}</h2><p>{e(intro)}</p>"
            + f"<h3>{e(fo)}</h3><ul>" + "".join(f"<li>{e(line(x, False))}</li>" for x in bp.get("top_fotn") or []) + "</ul>"
            + f"<h3>{e(po)}</h3><ul>" + "".join(f"<li>{e(line(x, True))}</li>" for x in bp.get("top_potn") or []) + "</ul>")


def bonus_bout_html(bp: dict | None, bout: dict, lang: str) -> str:
    """Fight page: this fight's Fight / Performance of the Night chances (the English page's "Bonus chances")."""
    x = seo.find_bonus_bout(bp, bout["fighter1"], bout["fighter2"])
    if not x:
        return ""
    fo, po = AWARD[lang]
    n = len(bp.get("bouts") or [])
    model = (bp.get("model") or {}).get("label") or "BonusCast"
    lean = (x.get("potn_lean") or {}).get("name")
    if lang == "es":
        h2 = "Probabilidad de bono"
        s = (f"{fo}: {pct(x['p_fotn'], lang)} (n.º {x['rank_fotn']} de {n} peleas de la cartelera). {po}: "
             f"{pct(x['p_potn'], lang)} (n.º {x['rank_potn']} de {n})" + (f", sobre todo para {lean}." if lean else "."))
    else:
        h2 = "Chance de bônus"
        s = (f"{fo}: {pct(x['p_fotn'], lang)} ({x['rank_fotn']}ª de {n} lutas do card). {po}: "
             f"{pct(x['p_potn'], lang)} ({x['rank_potn']}ª de {n})" + (f", principalmente para {lean}." if lean else "."))
    reasons = [r for r in (bonus_reason(x.get(k), lang) for k in ("fotn_reason", "potn_reason")) if r]
    return (f"<h2>{e(h2)}</h2><p>{e(model)} - {e(tidy(s))}</p>"
            + ("<ul>" + "".join(f"<li>{e(r)}</li>" for r in dict.fromkeys(reasons)) + "</ul>" if reasons else ""))


# --------------------------------------------------------------------------- fight pages
def fight_page(fd: dict, ev: dict, f: dict, lang: str) -> LocalizedPage:
    b, slug = fd["bout"], fd["slug"]
    t = T[lang]
    a, c = b["fighter1"]["name"], b["fighter2"]["name"]
    pk = b["pick"]
    w, lo = pk["winner"], loser_of(b)
    sev, name = short_name(ev["name"]), ev["name"]
    rounds = b.get("scheduled_rounds") or 3
    wc = weight(b.get("weight_class"), lang)
    h = how(pk, lang)
    alts = {lg: fight_path(lg, slug) for lg in ("en", "es", "pt")}
    path = alts[lang]
    ev_path = event_path(lang, ev["slug"])
    when, at = on_date(ev.get("date"), lang), where(ev.get("location"), lang)
    summary = why_summary(b, lang)
    if lang == "es":
        if b.get("title_fight"):
            kind = f"en una pelea por el título{' de ' + wc if wc else ''} a {rounds} rounds en {name}"
        elif b.get("is_main_event"):
            kind = f"en la pelea estelar ({rounds} rounds{', ' + wc if wc else ''}) de {name}"
        else:
            kind = f"en una pelea{' de ' + wc if wc else ''} a {rounds} rounds en {name}"
        intro = (f"{a} y {c} se enfrentan {kind}, {when}{at}.{cap(the_model(lang))} pronostica {pick_clause(b, lang)}. "
                 f"Probabilidad de que la pelea termine por decisión: {pct(b.get('p_decision'), lang)}; por nocaut (KO/TKO): "
                 f"{pct(b.get('p_ko'), lang)}; por sumisión: {pct(b.get('p_sub'), lang)}.")
        title = f"{a} vs. {c}: predicción y pronóstico | {sev} | {SITE}"
        h1 = f"Predicción {a} vs. {c}"
        desc = (f"Predicción {a} vs. {c} para {sev}: {w} tiene un {pct(pk['p_win'], lang)} de probabilidad de ganar"
                + (f", muy probablemente {h}" if h else "") + ". Probabilidades por método y round, y los motivos del pronóstico.")
        faq = [
            {"q": f"¿Quién ganará {a} vs. {c}?",
             "a": f"El modelo le da a {w} un {pct(pk['p_win'], lang)} de probabilidad de vencer a {lo}." + (f" {summary}" if summary else "")},
            {"q": f"¿Cómo terminará {a} vs. {c}?",
             "a": (f"Resultado más probable: {w} {h} ({pct(pk.get('p_method'), lang)}). " if h else "")
             + f"En general: decisión {pct(b.get('p_decision'), lang)}, KO/TKO {pct(b.get('p_ko'), lang)}, "
               f"sumisión {pct(b.get('p_sub'), lang)}."},
            {"q": f"¿Cuándo es {a} vs. {c}?", "a": f"En {name}, {when}{at}."},
            {"q": "¿Qué precisión tienen estas predicciones?", "a": accuracy_sentence(f, lang)},
        ]
        rows = (("A_KO", f"{a} por nocaut (KO/TKO)"), ("A_SUB", f"{a} por sumisión"), ("A_DEC", f"{a} por decisión"),
                ("B_KO", f"{c} por nocaut (KO/TKO)"), ("B_SUB", f"{c} por sumisión"), ("B_DEC", f"{c} por decisión"))
        why_p = (f"Confianza: {conf(pk['p_win'], lang).lower()}. Los puntos indican cuánto cambia, aproximadamente, la "
                 f"probabilidad de victoria de {w} por cada factor.")
        links = (f'<a href="{seo.fighter_path(b["fighter1"].get("fighter_id"))}" hreflang="en">Estadísticas y récord de {e(a)} {t["in_en"]}</a> · '
                 f'<a href="{seo.fighter_path(b["fighter2"].get("fighter_id"))}" hreflang="en">Estadísticas y récord de {e(c)} {t["in_en"]}</a> · '
                 f'<a href="{ev_path}">Todas las predicciones de {e(sev)}</a>')
    else:
        if b.get("title_fight"):
            kind = f"em uma luta de {rounds} rounds valendo o cinturão{' do ' + wc if wc else ''} no {name}"
        elif b.get("is_main_event"):
            kind = f"na luta principal ({rounds} rounds{', ' + wc if wc else ''}) do {name}"
        else:
            kind = f"em uma luta de {rounds} rounds{' no ' + wc if wc else ''} no {name}"
        intro = (f"{a} e {c} se enfrentam {kind}, {when}{at}. {cap(the_model(lang))} prevê {pick_clause(b, lang)}. "
                 f"Chance de a luta terminar por decisão: {pct(b.get('p_decision'), lang)}; por nocaute (KO/TKO): "
                 f"{pct(b.get('p_ko'), lang)}; por finalização: {pct(b.get('p_sub'), lang)}.")
        title = f"Palpite {a} x {c}: previsão, método e round | {sev} | {SITE}"
        h1 = f"Palpite {a} x {c}"
        desc = (f"Palpite {a} x {c} no {sev}: {w} tem {pct(pk['p_win'], lang)} de chance de vitória"
                + (f", mais provavelmente {h}" if h else "") + ". Chances por método e round e os motivos do palpite.")
        faq = [
            {"q": f"Quem vence {a} x {c}?",
             "a": f"O modelo dá a {w} {pct(pk['p_win'], lang)} de chance de vencer {lo}." + (f" {summary}" if summary else "")},
            {"q": f"Como vai terminar {a} x {c}?",
             "a": (f"Resultado mais provável: {w} {h} ({pct(pk.get('p_method'), lang)}). " if h else "")
             + f"No geral: decisão {pct(b.get('p_decision'), lang)}, nocaute {pct(b.get('p_ko'), lang)}, "
               f"finalização {pct(b.get('p_sub'), lang)}."},
            {"q": f"Quando é {a} x {c}?", "a": f"No {name}, {when}{at}."},
            {"q": "Qual é a precisão desses palpites?", "a": accuracy_sentence(f, lang)},
        ]
        rows = (("A_KO", f"{a} por nocaute (KO/TKO)"), ("A_SUB", f"{a} por finalização"), ("A_DEC", f"{a} por decisão"),
                ("B_KO", f"{c} por nocaute (KO/TKO)"), ("B_SUB", f"{c} por finalização"), ("B_DEC", f"{c} por decisão"))
        why_p = (f"Confiança: {conf(pk['p_win'], lang).lower()}. Os pontos indicam quanto cada fator muda, aproximadamente, "
                 f"a chance de vitória de {w}.")
        links = (f'<a href="{seo.fighter_path(b["fighter1"].get("fighter_id"))}" hreflang="en">Estatísticas e cartel de {e(a)} {t["in_en"]}</a> · '
                 f'<a href="{seo.fighter_path(b["fighter2"].get("fighter_id"))}" hreflang="en">Estatísticas e cartel de {e(c)} {t["in_en"]}</a> · '
                 f'<a href="{ev_path}">Todos os palpites do {e(sev)}</a>')
    intro = tidy(intro)
    faq = [{"q": q["q"], "a": tidy(q["a"])} for q in faq]
    body = [f"<h1>{e(h1)}</h1>", f"<p>{e(intro)}</p>", note(lang),
            f"<h2>{e(t['fight_h2'])}</h2><table><tbody>"
            f"<tr><th>{e(t['row_pick'])}</th><td>{e(w)} ({pct(pk['p_win'], lang)})</td></tr>"
            f"<tr><th>{e(t['row_method'])}</th><td>{e(method_name(pk['method'], lang))} ({pct(pk.get('p_method'), lang)})</td></tr>"
            + ("".join(f"<tr><th>{e(lbl)}</th><td>{pct(b['outcomes'].get(k), lang)}</td></tr>" for k, lbl in rows)
               if b.get("outcomes") else "") + "</tbody></table>"]
    why = b.get("why") or {}
    facs = (why.get("factors_for") or []) + (why.get("factors_against") or [])
    if facs:
        body.append(f"<h2>{e(t['why_h2'])}</h2>" + (f"<p>{e(summary)}</p>" if summary else "") + f"<p>{e(why_p)}</p><ul>" + "".join(
            f"<li><strong>{e(factor_label(x, lang))}</strong> ({seo.factor_points(x['impact'], pk['p_win']):+d} pts): "
            f"{e(factor_detail(x.get('detail') or '', (a, c), lang))}</li>" for x in facs) + "</ul>")
    body.append(round_history_html(fd.get("round_history"), lang))
    body.append(bonus_bout_html(ev.get("bonus"), b, lang))
    body.append(faq_html(faq, lang))
    body.append(cta(lang, alts["en"]))
    body.append(f"<p>{links}</p>")
    jl = [breadcrumbs((t["breadcrumb"], HUB[lang]), (sev, ev_path), (vs(a, c, lang), path))]
    if ev.get("date"):
        jl.append({"@type": "SportsEvent", "name": vs(a, c, lang), "startDate": ev["date"], "sport": "Mixed martial arts",
                   "eventStatus": "https://schema.org/EventScheduled", "url": seo.SITE_URL() + path, "inLanguage": HTML_LANG[lang],
                   "superEvent": {"@type": "SportsEvent", "name": name},
                   "competitor": [{"@type": "Person", "name": a}, {"@type": "Person", "name": c}],
                   **({"location": {"@type": "Place", "name": ev["location"], "address": ev["location"]}} if ev.get("location") else {})})
    return LocalizedPage(lang, alts, path, title, tidy(desc), wrap("".join(body), lang, alts), jl)


# --------------------------------------------------------------------------- event pages (upcoming / hypothetical)
def bout_table(fds: list[dict], lang: str) -> str:
    t = T[lang]
    rows = []
    for fd in fds:
        b = fd["bout"]
        pk = b["pick"]
        lab = vs(b["fighter1"]["name"], b["fighter2"]["name"], lang)
        rnd = (pk.get("round") or {}).get("round") if pk["method"] != "Decision" else None
        rows.append(f'<tr><td><a href="{fight_path(lang, fd["slug"])}">{e(lab)}</a>{e(t["main_tag"]) if b.get("is_main_event") else ""}</td>'
                    f"<td>{e(pk['winner'])}</td><td>{pct(pk['p_win'], lang)}</td><td>{e(conf(pk['p_win'], lang))}</td>"
                    f"<td>{e(method_name(pk['method'], lang))}</td><td>{e(rnd or '-')}</td></tr>")
    return (f"<table><thead><tr><th>{t['th_fight']}</th><th>{t['th_pick']}</th><th>{t['th_win']}</th><th>{t['th_conf']}</th>"
            f"<th>{t['th_method']}</th><th>{t['th_round']}</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")


def event_page(ev: dict, events: list[dict], f: dict, lang: str) -> LocalizedPage:
    t = T[lang]
    res, pd = ev.get("res") or {}, ev.get("page_data") or {}
    name, sev, slug = ev["name"], short_name(ev["name"]), ev["slug"]
    fds = list(ev.get("fight_data") or [])
    main_fd = next((fd for fd in fds if fd["bout"].get("is_main_event")), None)
    main = main_fd["bout"] if main_fd else None
    ann = res.get("announced_main_event")
    matchups = res.get("matchups") or []
    alts = {lg: event_path(lg, slug) for lg in ("en", "es", "pt")}
    path = alts[lang]
    when, at = on_date(ev.get("date"), lang), where(ev.get("location"), lang)
    v = vs(ann["fighter1"], ann["fighter2"], lang) if ann else None
    n = len(fds)
    numbered = bool(re.match(r"UFC \d", sev))
    label = sev if numbered else f"{sev} ({nice_date(ev.get('date'), lang, False)})"
    top3 = "; ".join(f"{vs(m['fighter1']['name'], m['fighter2']['name'], lang)} ({pct(m['probability'], lang, 1)})"
                     for m in matchups[:3])
    if lang == "es":
        if ev.get("hypothetical"):
            title = f"Predicciones {sev}: ¿quién encabezará {sev}? | {SITE}"
            h1 = f"Predicciones {sev}: ¿cuál será la pelea estelar?"
            intro = (f"{sev} todavía no figura en el calendario oficial de UFC; el modelo lo espera alrededor del "
                     f"{nice_date(ev.get('date'), lang, False)}. Abajo, los emparejamientos con más probabilidades de encabezarlo, "
                     f"según los rankings actuales, la actividad de los peleadores y los patrones de programación.")
        elif main and v:
            title = f"Predicciones {sev}: {v} y todas las peleas | {SITE}"
            h1 = f"{name}: predicciones y pronósticos"
            intro = (f"{name} se celebra {when}{at}. En la pelea estelar, {the_model(lang)} pronostica {pick_clause(main, lang)}. "
                     + (f"Abajo: ganador, método y round previstos para las {n} peleas anunciadas." if n > 1 else
                        "Abajo: ganador, método y round previstos para la pelea anunciada."))
        elif v:
            title = f"Predicciones {sev}: {v} | {SITE}"
            h1 = f"{name}: predicciones"
            intro = (f"{name} se celebra {when}{at}, con {v} como pelea estelar. Los pronósticos de cada pelea aparecerán "
                     f"aquí a medida que se confirmen los combates.")
        else:
            title = f"Predicciones {label}: ¿quién encabezará la cartelera? | {SITE}"
            h1 = f"Predicciones {name}: ¿cuál será la pelea estelar?"
            intro = (f"{name} se celebra {when}{at}. La pelea estelar todavía no se ha anunciado"
                     + (f"; el emparejamiento más probable según el modelo es {vs(matchups[0]['fighter1']['name'], matchups[0]['fighter2']['name'], lang)} "
                        f"({pct(matchups[0]['probability'], lang, 1)})." if matchups else ".")
                     + ((f" Abajo, los pronósticos de las {n} peleas anunciadas hasta ahora." if n > 1 else
                         " Abajo, el pronóstico de la pelea anunciada hasta ahora.") if n else ""))
        faq = []
        if not ev.get("hypothetical"):
            faq.append({"q": f"¿Cuándo es {sev}?", "a": f"{name} se celebra {when}{at}."})
        if v:
            faq.append({"q": f"¿Cuál es la pelea estelar de {sev}?", "a": f"{v} es la pelea estelar de {name}."})
        elif matchups:
            faq.append({"q": f"¿Quién encabezará {sev}?",
                        "a": f"Todavía no se ha anunciado. Las peleas estelares más probables según el modelo: {top3}. "
                             f"Incluso la primera opción está lejos de ser segura: hay muchos emparejamientos posibles."})
        if main:
            faq.append({"q": f"¿Quién ganará {vs(main['fighter1']['name'], main['fighter2']['name'], lang)}?",
                        "a": f"El modelo pronostica {pick_clause(main, lang)}."})
        faq.append({"q": "¿Qué precisión tienen estas predicciones?", "a": accuracy_sentence(f, lang)})
        picks_h2 = f"{sev}: pronósticos pelea por pelea (ganador, método y round)"
        mu_h2 = f"Peleas estelares más probables de {sev}"
        start = "Horarios (UTC): primera pelea {first}{main}."
        main_card = ", cartelera principal {x}"
        dis_li = "{fight}: el modelo elige a {pick} ({p}); favorito: {fav}"
        chg_li = "{fight}: primero {first} ({p1}, {d}), ahora {last} ({p2})"
    else:
        if ev.get("hypothetical"):
            title = f"Palpites {sev}: quem fará a luta principal do {sev}? | {SITE}"
            h1 = f"Palpites {sev}: qual será a luta principal?"
            intro = (f"O {sev} ainda não está no calendário oficial do UFC; o modelo prevê o evento por volta de "
                     f"{nice_date(ev.get('date'), lang, False)}. Abaixo, os confrontos com mais chances de serem a luta "
                     f"principal, com base nos rankings atuais, na atividade dos lutadores e nos padrões de agendamento.")
        elif main and v:
            title = f"Palpites {sev}: {vs(ann['fighter1'], ann['fighter2'], lang, True)} e todas as lutas | {SITE}"
            h1 = f"{name}: palpites e previsões"
            intro = (f"O {name} acontece {when}{at}. Na luta principal, {the_model(lang)} prevê {pick_clause(main, lang)}. "
                     + (f"Abaixo: vencedor, método e round previstos para as {n} lutas anunciadas." if n > 1 else
                        "Abaixo: vencedor, método e round previstos para a luta anunciada."))
        elif v:
            title = f"Palpites {sev}: {vs(ann['fighter1'], ann['fighter2'], lang, True)} | {SITE}"
            h1 = f"{name}: palpites"
            intro = (f"O {name} acontece {when}{at}, com {v} na luta principal. Os palpites de cada luta aparecem aqui "
                     f"à medida que os combates são confirmados.")
        else:
            title = f"Palpites {label}: quem fará a luta principal? | {SITE}"
            h1 = f"Palpites {name}: qual será a luta principal?"
            intro = (f"O {name} acontece {when}{at}. A luta principal ainda não foi anunciada"
                     + (f"; o confronto mais provável segundo o modelo é {vs(matchups[0]['fighter1']['name'], matchups[0]['fighter2']['name'], lang)} "
                        f"({pct(matchups[0]['probability'], lang, 1)})." if matchups else ".")
                     + ((f" Abaixo, os palpites das {n} lutas anunciadas até agora." if n > 1 else
                         " Abaixo, o palpite da luta anunciada até agora.") if n else ""))
        faq = []
        if not ev.get("hypothetical"):
            faq.append({"q": f"Quando é o {sev}?", "a": f"O {name} acontece {when}{at}."})
        if v:
            faq.append({"q": f"Qual é a luta principal do {sev}?", "a": f"{v} é a luta principal do {name}."})
        elif matchups:
            faq.append({"q": f"Quem fará a luta principal do {sev}?",
                        "a": f"Ainda não foi anunciada. As lutas principais mais prováveis segundo o modelo: {top3}. "
                             f"Mesmo a opção mais provável está longe de ser certa: muitos confrontos são possíveis."})
        if main:
            faq.append({"q": f"Quem vence {vs(main['fighter1']['name'], main['fighter2']['name'], lang, True)}?",
                        "a": f"O modelo prevê {pick_clause(main, lang)}."})
        faq.append({"q": "Qual é a precisão desses palpites?", "a": accuracy_sentence(f, lang)})
        picks_h2 = f"{sev}: palpites luta a luta (vencedor, método e round)"
        mu_h2 = f"Lutas principais mais prováveis do {sev}"
        start = "Horários (UTC): primeira luta {first}{main}."
        main_card = ", card principal {x}"
        dis_li = "{fight}: o modelo escolhe {pick} ({p}); favorito: {fav}"
        chg_li = "{fight}: antes {first} ({p1}, {d}), agora {last} ({p2})"
    intro = tidy(intro)
    faq = [{"q": q["q"], "a": tidy(q["a"])} for q in faq]
    parts = [f"<h1>{e(h1)}</h1>", f"<p>{e(intro)}</p>"]
    st = pd.get("start") or {}
    if st.get("first_bout_utc"):
        mc = main_card.format(x=utc(st.get("main_card_utc"))) if st.get("main_card_utc") else ""
        parts.append(f"<p>{e(start.format(first=utc(st['first_bout_utc']), main=mc))}</p>")
    parts.append(note(lang))
    if fds:
        parts.append(f"<h2>{e(picks_h2)}</h2>" + bout_table(fds, lang))
        for fd in fds:
            s = why_summary(fd["bout"], lang)
            if s:
                b = fd["bout"]
                parts.append(f'<p><a href="{fight_path(lang, fd["slug"])}">{e(vs(b["fighter1"]["name"], b["fighter2"]["name"], lang))}</a>: {e(s)}</p>')
        parts.append(bonus_section_html(ev.get("bonus"), lang))
    if matchups and not (main and v):
        rows = "".join(f"<tr><td>{m['rank']}</td><td>{e(vs(m['fighter1']['name'], m['fighter2']['name'], lang))}</td>"
                       f"<td>{e(cap(weight(m.get('division'), lang)))}</td><td>{pct(m['probability'], lang, 1)}</td></tr>"
                       for m in matchups[:10])
        parts.append(f"<h2>{e(mu_h2)}</h2><table><thead><tr><th>#</th><th>{t['th_pairing']}</th><th>{t['th_div']}</th>"
                     f"<th>{t['th_chance']}</th></tr></thead><tbody>{rows}</tbody></table>")
    if pd.get("disagreements"):
        parts.append(f"<h2>{e(t['disagree_h2'])}</h2><p>{e(t['disagree_p'])}</p><ul>" + "".join(
            f"<li>{e(dis_li.format(fight=x['fight'], pick=x['model_pick'], p=pct(x['p_win'], lang), fav=x['favourite']))}</li>"
            for x in pd["disagreements"]) + "</ul>")
    if pd.get("pick_changes"):
        parts.append(f"<h2>{e(t['changes_h2'])}</h2><p>{e(t['changes_p'])}</p><ul>" + "".join(
            f"<li>{e(chg_li.format(fight=c['fight'], first=c['first_pick'], p1=pct(c['first_p'], lang), d=nice_date((c.get('first_at') or '')[:10], lang, False), last=c['last_pick'], p2=pct(c['last_p'], lang)))}</li>"
            for c in pd["pick_changes"]) + "</ul>")
    parts.append(faq_html(faq, lang))
    others = [x for x in events if x["slug"] != slug][:8]
    if others:
        parts.append(f"<h2>{e(t['others_h2'])}</h2><ul>" + "".join(
            f'<li><a href="{event_path(lang, x["slug"])}">{e(x["name"])}</a> - {e(nice_date(x.get("date"), lang, False))}</li>'
            for x in others) + "</ul>")
    parts.append(cta(lang, alts["en"], f' · <a href="{HUB[lang]}">{e(t["all_hub"])}</a>'))
    jl = [breadcrumbs((t["breadcrumb"], HUB[lang]), (sev, path))]
    if not ev.get("hypothetical") and ev.get("date"):
        se = {"@type": "SportsEvent", "name": name, "startDate": ev["date"], "sport": "Mixed martial arts",
              "eventStatus": "https://schema.org/EventScheduled", "url": seo.SITE_URL() + path, "inLanguage": HTML_LANG[lang],
              "organizer": {"@type": "Organization", "name": "UFC", "url": "https://www.ufc.com"}}
        if ev.get("location"):
            se["location"] = {"@type": "Place", "name": ev["location"], "address": ev["location"]}
        if ann:
            se["competitor"] = [{"@type": "Person", "name": ann["fighter1"]}, {"@type": "Person", "name": ann["fighter2"]}]
        jl.append(se)
    return LocalizedPage(lang, alts, path, title, describe(intro), wrap("".join(parts), lang, alts), jl, intro=intro)


# --------------------------------------------------------------------------- past events (predictions vs results)
def past_page(p: dict, f: dict, lang: str) -> LocalizedPage:
    t = T[lang]
    name, sev, slug, d = p["name"], short_name(p["name"]), p["slug"], p.get("date")
    sm = p.get("summary") or {}
    n, hits, mh = sm.get("scored") or 0, sm.get("winner_hits") or 0, sm.get("method_hits") or 0
    vf = p.get("vs_favourites") or {}
    alts = {lg: event_path(lg, slug) for lg in ("en", "es", "pt")}
    path = alts[lang]
    when = on_date(d, lang)
    if lang == "es":
        if n:
            intro = (f"{name} se celebró {when}. Los últimos pronósticos del modelo antes de la noche de peleas acertaron "
                     f"{hits} de {n} ganadores ({pct(hits / n, lang)}) y {mh} pronósticos de ganador y método"
                     + (f"; los favoritos de las apuestas ganaron {vf['favourites']} de las {vf['n']} peleas que tenían "
                        f"favorito (el modelo, {vf['model']} de {vf['n']})" if vf.get("n") else "")
                     + ". No se cuentan los empates, las peleas sin resultado ni las canceladas.")
        else:
            intro = (f"{name} se celebró {when}. Los resultados se evalúan automáticamente en cuanto se publican; abajo "
                     f"están los últimos pronósticos del modelo antes de la noche de peleas.")
        title = f"Predicciones {sev} vs. resultados: así le fue al modelo | {SITE}"
        h1 = f"{name}: predicciones vs. resultados"
        faq = [{"q": f"¿Cómo les fue a las predicciones de {sev}?", "a": intro},
               {"q": "¿Qué precisión tiene el modelo a lo largo de muchos eventos?", "a": accuracy_sentence(f, lang)}]
        lock = "Pronósticos finales congelados el {at} (UTC) · huella SHA-256 de los {n} pronósticos: "
    else:
        if n:
            intro = (f"O {name} aconteceu {when}. Os últimos palpites do modelo antes da noite de lutas acertaram {hits} de "
                     f"{n} vencedores ({pct(hits / n, lang)}) e {mh} palpites de vencedor e método"
                     + (f"; os favoritos das casas de apostas venceram {vf['favourites']} das {vf['n']} lutas que tinham "
                        f"favorito (o modelo, {vf['model']} de {vf['n']})" if vf.get("n") else "")
                     + ". Empates, lutas sem resultado e lutas canceladas ficam de fora.")
        else:
            intro = (f"O {name} aconteceu {when}. Os resultados são avaliados automaticamente assim que são publicados; "
                     f"abaixo estão os últimos palpites do modelo antes da noite de lutas.")
        title = f"Palpites {sev} x resultados: como o modelo se saiu | {SITE}"
        h1 = f"{name}: palpites x resultados"
        faq = [{"q": f"Como foram os palpites do {sev}?", "a": intro},
               {"q": "Qual é a precisão do modelo ao longo de muitos eventos?", "a": accuracy_sentence(f, lang)}]
        lock = "Palpites finais congelados em {at} (UTC) · impressão digital SHA-256 dos {n} palpites: "
    intro = tidy(intro)
    faq = [{"q": q["q"], "a": tidy(q["a"])} for q in faq]
    rows = []
    for r in p.get("results") or []:
        shown = r.get("actual_winner") or (t["draw"] if r.get("actual_method") else "-")
        am = f" - {method_name(r['actual_method'], lang)}" if r.get("actual_method") else ""
        fight = r["fight"]
        rows.append(f"<tr><td>{e(fight)}{e(t['main_tag']) if r.get('main') else ''}</td><td>{e(r.get('pick'))} "
                    f"({pct(r.get('p_win'), lang)}, {e(method_name(r.get('method'), lang))})</td><td>{e(shown)}{e(am)}</td>"
                    f"<td>{e(t.get(r.get('outcome') or '', r.get('outcome') or ''))}</td></tr>")
    lk = p.get("lock") or {}
    body = (f"<h1>{e(h1)}</h1><p>{e(intro)}</p>{note(lang)}<table><thead><tr><th>{t['th_fight']}</th><th>{t['th_model_pick']}</th>"
            f"<th>{t['th_result']}</th><th>{t['th_hit']}</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
            + (f"<p>{e(lock.format(at=utc(lk.get('locked_at')), n=lk['n']))}<code>{e(lk['sha256'])}</code></p>" if lk.get("sha256") else "")
            + faq_html(faq, lang) + cta(lang, alts["en"], f' · <a href="{HUB[lang]}">{e(t["all_hub"])}</a>'))
    jl = [breadcrumbs((t["breadcrumb"], HUB[lang]), (sev, path)),
          {"@type": "SportsEvent", "name": name, "startDate": d, "sport": "Mixed martial arts", "inLanguage": HTML_LANG[lang],
           "eventStatus": "https://schema.org/EventScheduled", "url": seo.SITE_URL() + path}]
    return LocalizedPage(lang, alts, path, title, describe(intro), wrap(body, lang, alts), jl, intro=intro)


# --------------------------------------------------------------------------- hub
def hub_page(events: list[dict], past: list[dict], f: dict, intros: dict[str, str], lang: str) -> LocalizedPage:
    t = T[lang]
    alts = dict(HUB)
    intros = {k: re.sub(r"\s*(Abajo|Abaixo)\b[^.]*\.$", "", v) for k, v in intros.items()}   # 'below: ...' reads wrong in a list
    items ="".join(f'<li><a href="{event_path(lang, ev["slug"])}">{e(ev["name"])}</a> - '
                    f'{e(nice_date(ev.get("date"), lang, False))}. {e(intros.get(ev["slug"], ""))}</li>' for ev in events)
    if lang == "es":
        title = f"Predicciones y pronósticos UFC para cada evento | {SITE}"
        desc = ("Predicciones de UFC para cada cartelera: quién encabezará el evento y ganador, método y round de cada pelea, "
                "con un modelo estadístico de precisión pública.")
        h1 = "Predicciones y pronósticos de UFC para los próximos eventos"
        lead = ("Predicciones basadas en datos para cada próximo evento de UFC: quién encabezará la cartelera (incluso antes "
                "de que se anuncie la pelea estelar) y el ganador, el método y el round de cada pelea anunciada, con un "
                "modelo entrenado con todas las peleas de UFC desde 1994. Uno de sus ratings también mira quién era favorito "
                "en las peleas anteriores de cada peleador.")
    else:
        title = f"Palpites UFC: previsões para todos os próximos eventos | {SITE}"
        desc = ("Palpites do UFC para cada card: quem fará a luta principal e vencedor, método e round de cada luta, de um "
                "modelo estatístico com histórico de acertos público.")
        h1 = "Palpites e previsões do UFC para os próximos eventos"
        lead = ("Previsões baseadas em dados para cada próximo evento do UFC: quem fará a luta principal (mesmo antes do "
                "anúncio oficial) e o vencedor, o método e o round de cada luta anunciada, com um modelo treinado com "
                "todas as lutas do UFC desde 1994. Um dos seus ratings também olha quem era favorito nas lutas anteriores "
                "de cada lutador.")
    body = (f"<h1>{e(h1)}</h1><p>{e(lead)} {e(accuracy_sentence(f, lang))}</p>{note(lang)}"
            f"<h2>{e(t['upcoming_h2'])}</h2><ul>{items}</ul>")
    if past:
        body += f"<h2>{e(t['past_h2'])}</h2><ul>" + "".join(
            f'<li><a href="{event_path(lang, p["slug"])}">{e(p["name"])}</a> - {e(intros.get(p["slug"], ""))}</li>'
            for p in past[:20]) + "</ul>"
    body += cta(lang, HUB["en"])
    return LocalizedPage(lang, alts, HUB[lang], title, desc, wrap(body, lang, alts), [breadcrumbs((t["breadcrumb"], HUB[lang]))])


# --------------------------------------------------------------------------- head tags, shells, sitemap
def head_tags(lang: str, alts: dict[str, str]) -> str:
    """hreflang alternates (en / es / pt / x-default) + Open Graph locale for one page in one language."""
    base = seo.SITE_URL()
    links = "".join(f'\n    <link rel="alternate" hreflang="{HREFLANG[lg]}" href="{e(base + alts[lg])}" />'
                    for lg in ("en", "es", "pt") if alts.get(lg))
    links += f'\n    <link rel="alternate" hreflang="x-default" href="{e(base + alts["en"])}" />'
    links += f'\n    <meta property="og:locale" content="{OG_LOCALE[lang]}" />'
    links += "".join(f'\n    <meta property="og:locale:alternate" content="{OG_LOCALE[lg]}" />'
                     for lg in ("en", "es", "pt") if lg != lang and alts.get(lg))
    return links


def _base_shell(out: Path) -> str:
    """The bare app shell (index.html is the homepage shell by now; same clean-up as seo.write)."""
    base = (out / "index.html").read_text(encoding="utf-8")
    base = re.sub(r'<div id="root">.*</div>(\s*<noscript)', r'<div id="root"></div>\1', base, count=1, flags=re.S)
    base = re.sub(r'\s*<script type="application/ld\+json">.*?</script>', "", base, flags=re.S)
    base = re.sub(r'\s*<meta name="robots" content="noindex" />', "", base)
    return base


def localized_shell(base: str, pg: LocalizedPage) -> str:
    html = seo.shell(base, pg)
    html = re.sub(r"<html\b([^>]*)>", lambda m: f'<html lang="{HTML_LANG[pg.lang]}"{re.sub(r" lang=.[^ >]*", "", m.group(1))}>',
                  html, count=1)
    html = re.sub(r"\s*<noscript>.*?</noscript>", "", html, count=1, flags=re.S)   # a static page needs no JavaScript
    return html.replace("</head>", f"{head_tags(pg.lang, pg.alts)}\n  </head>", 1)


def add_alternates(path: Path, alts: dict[str, str]) -> bool:
    """hreflang + og:locale on an English shell seo.write just wrote (fresh each build, so never doubled)."""
    if not path.exists():
        return False
    html = path.read_text(encoding="utf-8")
    if 'hreflang="es"' in html.split("</head>", 1)[0]:
        return True
    path.write_text(html.replace("</head>", f"{head_tags('en', alts)}\n  </head>", 1), encoding="utf-8")
    return True


def write_sitemap(out: Path, pages: list[LocalizedPage], lm: dict[str, str]) -> None:
    base = seo.SITE_URL()
    body = []
    for pg in pages:
        alt = "".join(f'<xhtml:link rel="alternate" hreflang="{HREFLANG[lg]}" href="{xml_escape(base + pg.alts[lg])}"/>'
                      for lg in ("en", "es", "pt"))
        alt += f'<xhtml:link rel="alternate" hreflang="x-default" href="{xml_escape(base + pg.alts["en"])}"/>'
        body.append(f"  <url><loc>{xml_escape(base + pg.path)}</loc><lastmod>{lm[pg.path]}</lastmod>{alt}</url>\n")
    (out / "sitemap-i18n.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n' + "".join(body) + "</urlset>\n", encoding="utf-8")
    idx_p = out / "sitemap.xml"
    idx = idx_p.read_text(encoding="utf-8") if idx_p.exists() else (
        '<?xml version="1.0" encoding="UTF-8"?>\n<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n</sitemapindex>\n')
    idx = re.sub(r"\s*<sitemap><loc>[^<]*/sitemap-i18n\.xml</loc>.*?</sitemap>", "", idx, flags=re.S)
    newest = max(lm.values(), default=date.today().isoformat())
    idx = idx.replace("</sitemapindex>", f"  <sitemap><loc>{base}/sitemap-i18n.xml</loc><lastmod>{newest}</lastmod></sitemap>\n"
                                         "</sitemapindex>", 1)
    idx_p.write_text(idx, encoding="utf-8")


def _redirects(out: Path) -> None:
    """/es and /pt lead to the language hubs (before the catch-all 404 rule)."""
    p = out / "_redirects"
    if not p.exists():
        return
    txt = p.read_text(encoding="utf-8")
    add = "".join(f"/{lg}  {HUB[lg]}  302\n" for lg in LANGS if f"\n/{lg}  {HUB[lg]}  302\n" not in "\n" + txt)
    if add:
        m = re.search(r"^/\*\s", txt, flags=re.M)   # the catch-all line, not '/data/*'
        txt = txt[:m.start()] + add + txt[m.start():] if m else txt + add
        p.write_text(txt, encoding="utf-8")


def _indexnow(out: Path, urls: list[str]) -> None:
    p = out.parent / f"{out.name}-indexnow.json"
    if not urls or not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    d["urls"] = list(dict.fromkeys((d.get("urls") or []) + urls))
    p.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")


def _past_events(out: Path, upcoming: set[str]) -> list[dict]:
    """Past events' page data written by seo.build (predictions vs results), newest first."""
    idx = seo._load(out / "data" / "pages" / "events.json") or {}
    res = []
    for x in idx.get("past") or []:
        if x.get("slug") in upcoming:
            continue
        p = seo._load(out / "data" / "pages" / "event" / f"{x['slug']}.json")
        if p and p.get("status") == "past":
            res.append(p)
    return res


# --------------------------------------------------------------------------- entry point
def build_localized(out: Path, events: list[dict], f: dict) -> list[LocalizedPage]:
    """Spanish + Portuguese event / fight / hub pages, written after seo.write; returns the pages."""
    out = Path(out)
    pages: list[LocalizedPage] = []
    up = {ev["slug"] for ev in events}
    past = _past_events(out, up)
    for lang in LANGS:
        intros: dict[str, str] = {}
        for ev in events:
            if not ev.get("page_data"):
                continue
            pg = event_page(ev, events, f, lang)
            intros[ev["slug"]] = pg.intro
            pages.append(pg)
            pages += [fight_page(fd, ev, f, lang) for fd in ev.get("fight_data") or []]
        for p in past:
            pg = past_page(p, f, lang)
            intros[p["slug"]] = pg.intro
            pages.append(pg)
        pages.append(hub_page(events, past, f, intros, lang))
    # link previews: the English pick cards (they show names and numbers)
    for pg in pages:
        kind = "fights" if pg.path.startswith(tuple(FIGHT_DIR[lg] + "/" for lg in LANGS)) else "predictions"
        slug = pg.path.rsplit("/", 1)[1]
        if pg.path not in HUB.values() and (out / "og" / kind / f"{slug}.png").exists():
            pg.image = f"/og/{kind}/{slug}.png"
    base = _base_shell(out)
    for pg in pages:
        fp = out / pg.file()
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(localized_shell(base, pg), encoding="utf-8")
    # the English versions point to their translations
    for pg in pages:
        if pg.lang == "es":
            add_alternates(out / (pg.alts["en"].lstrip("/") + ".html"), pg.alts)
    lm = seo._lastmods(pages)
    write_sitemap(out, pages, lm)
    _redirects(out)
    today = date.today().isoformat()
    _indexnow(out, [seo.SITE_URL() + pg.path for pg in pages if lm[pg.path] == today])
    seo.log.info("SEO i18n: %d Spanish / Portuguese pages (%d past events)", len(pages), len(past))
    return pages
