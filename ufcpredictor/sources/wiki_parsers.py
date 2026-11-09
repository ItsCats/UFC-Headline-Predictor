"""Pure wikitext parsers for the Wikipedia source (no network, no DB).

The rankings parser is applied to ~200 historical revisions of the article
"UFC rankings" (2017-08 .. now) whose layout drifted over time:

* 2017-2019: ``=== Heavyweight ===`` under ``== Weight class rankings ==``; champion given on a
  ``'''Champion: [[X]] (17-2)'''`` line above the table; interim champion marked in a row cell.
* 2020: ``== Heavyweight ==``; the champion line moved into the table caption (``|+``).
* 2021: headings with wikilinks and weight limits; champion row ``! '''{{Tooltip|C|Champion}}'''``;
  a single "Next fight" column (``vs. [[X]] ([[UFC 265]])``); ``||`` cell separators.
* 2022+: two header rows (``Last fight`` / ``Next fight`` groups with Event/Opponent/Ref),
  separate ISO flag column, ``{{Tooltip|IC|Interim Champion}}``, ties via ``rowspan`` on the rank cell.
* 2026-06+: ``==Men's Meta rankings==`` *and* ``== Men's media rankings ==`` containing the
  same divisions; entries carry ``system`` = ``"meta"`` / ``"media"``.

Instead of hard-coding one layout, the parser (1) splits the page into a heading tree,
(2) parses every wikitable into a cell grid with rowspan/colspan expanded, and (3) maps
columns by their header labels (falling back to position/first-link heuristics).

Unknown values are ``None``; nothing is guessed. Output that looks wrong raises
:class:`~ufcpredictor.errors.ParseError`.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable

import mwparserfromhell
from mwparserfromhell.nodes import (
    Argument, Comment, ExternalLink, Heading, HTMLEntity, Tag, Template, Text, Wikilink,
)

from ..errors import ParseError
from ..ingest.normalize import (
    DIVISIONS, canonical_country, canonical_division, normalize_name, parse_location,
)
from ..logging_setup import get_logger

log = get_logger("sources.wiki_parsers")
COMPONENT = "wikipedia"

P4P_DIVISIONS = ("P4P", "Women's P4P")

# --------------------------------------------------------------------------- preprocessing
_COMMENT_RE = re.compile(r"<!--.*?(?:-->|$)", re.S)
_REF_SELF_RE = re.compile(r"<ref\b[^>]*?/\s*>", re.I)
# a <ref>..</ref> pair never spans a table-row boundary; this keeps an unclosed <ref> from
# swallowing the rest of the table
_REF_PAIR_RE = re.compile(r"<ref\b[^>]*>(?:(?!<ref\b|\n\s*\|-|\n\s*\|\}).)*?</ref\s*>", re.I | re.S)
_REF_UNCLOSED_RE = re.compile(r"<ref\b[^>]*>[^\n]*", re.I)
_REFERENCES_RE = re.compile(r"<references\b[^>]*?(?:/>|>.*?</references>)", re.I | re.S)


def strip_refs_and_comments(text: str) -> str:
    """Remove HTML comments, ``<ref>`` footnotes (incl. self-closing and unclosed ones)."""
    text = _COMMENT_RE.sub("", text)
    text = _REFERENCES_RE.sub("", text)
    text = _REF_SELF_RE.sub("", text)
    text = _REF_PAIR_RE.sub("", text)
    text = _REF_UNCLOSED_RE.sub("", text)
    return text


# --------------------------------------------------------------------------- rendering
_FLAG_TEMPLATES = {"flagicon", "flag", "flagu", "flagcountry", "flagicon image", "flag icon", "fb", "flagdeco"}
_FLAG_ATHLETE = {"flagathlete", "flagsport"}
_FIRST_PARAM = {
    "tooltip", "small", "nowrap", "nobold", "big", "abbr", "center", "strong", "b", "won", "lost", "draw",
    "nobr", "no wrap", "resize", "midsize", "smaller", "larger", "ill", "interlanguage link", "lang",
    "nowrap begin", "noitalic", "plainlist", "hlist", "nbsp", "allcaps", "tooltip2", "sup", "sub", "em", "mono",
    "abbrlink", "hover title", "transl", "tlit",
}
_SECOND_PARAM = {"color", "colour", "font color", "fontcolor", "text color", "sort", "sortkey", "lang-x"}
_LITERAL = {"n/a": "N/A", "na": "N/A", "tba": "TBA", "tbd": "TBD", "dash": "–", "ndash": "–", "mdash": "—",
            "snd": " – ", "spaced ndash": " – ", "nbsp": " ", "!": "|", "=": "=", "yes": "Yes", "no": "No"}
_SILENT = {"steady", "increase", "decrease", "fluc", "new entry", "new", "re-entry", "ref", "efn", "refn", "sfn",
           "citation needed", "cn", "clarify", "when", "who", "dead link", "see also", "main", "anchor",
           "short description", "use mdy dates", "use dmy dates", "sticky header", "clear", "-", "portal",
           "reflist", "notelist", "tl", "increase2", "decrease2", "nts", "dagger", "double-dagger"}
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
_MONTH_ABBR = {k[:3]: v for k, v in _MONTHS.items()} | {"sept": 9}


def _tname(t: Template) -> str:
    return str(t.name).strip().lower().replace("_", " ")


def _positional(t: Template) -> list[str]:
    return [str(p.value).strip() for p in t.params if not p.showkey]


def _named(t: Template, key: str) -> str | None:
    for p in t.params:
        if p.showkey and str(p.name).strip().lower() == key:
            return str(p.value).strip()
    return None


def _render_nodes(nodes: Iterable[Any]) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, Text):
            out.append(str(node.value))
        elif isinstance(node, Wikilink):
            title = str(node.title).strip()
            low = title.lower().lstrip(":")
            if low.startswith(("file:", "image:", "category:")) and not title.startswith(":"):
                continue
            out.append(_render_nodes(node.text.nodes) if node.text is not None else title.lstrip(":"))
        elif isinstance(node, ExternalLink):
            if node.title is not None:
                out.append(_render_nodes(node.title.nodes))
        elif isinstance(node, Template):
            out.append(_render_template(node))
        elif isinstance(node, Tag):
            tag = str(node.tag).lower()
            if tag in ("br", "hr"):
                out.append(" ")
            elif tag in ("ref", "references"):
                continue
            elif node.contents is not None:
                out.append(_render_nodes(node.contents.nodes))
        elif isinstance(node, HTMLEntity):
            out.append(node.normalize())
        elif isinstance(node, Heading):
            out.append(_render_nodes(node.title.nodes))
        elif isinstance(node, (Comment, Argument)):
            continue
        else:  # pragma: no cover - future node types
            out.append(str(node))
    return "".join(out)


def _render_template(t: Template) -> str:
    name = _tname(t)
    pos = [p for p in t.params if not p.showkey]
    if name in _LITERAL and not pos:
        return _LITERAL[name]
    if name in ("n/a", "na", "tba", "tbd"):
        return _render_nodes(pos[0].value.nodes) if pos and str(pos[0].value).strip() else _LITERAL[name]
    if name in _FLAG_TEMPLATES or name in _SILENT or name.startswith("flagicon") or name.startswith("cite"):
        return ""
    if name in _FLAG_ATHLETE:
        return _render_nodes(pos[0].value.nodes) if pos else ""
    if name in ("dts", "start date", "start date and age", "date", "birth date", "end date"):
        d = template_date(t)
        return d or " ".join(str(p.value).strip() for p in pos)
    if name == "sortname" and len(pos) >= 2:
        return f"{_render_nodes(pos[0].value.nodes).strip()} {_render_nodes(pos[1].value.nodes).strip()}"
    if name in _SECOND_PARAM:
        if len(pos) >= 2:
            return _render_nodes(pos[1].value.nodes)
        return _render_nodes(pos[0].value.nodes) if pos else ""
    if name in _FIRST_PARAM:
        return _render_nodes(pos[0].value.nodes) if pos else ""
    return ""


def render_text(wikitext: str | Any) -> str:
    """Plain display text of a wikitext fragment (links -> labels, known templates rendered)."""
    code = wikitext if hasattr(wikitext, "nodes") else mwparserfromhell.parse(str(wikitext or ""))
    s = _render_nodes(code.nodes)
    s = html.unescape(s).replace("\xa0", " ").replace("​", "")
    s = s.replace("'''", "").replace("''", "")
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Link:
    title: str | None   # article title (None for plain text / red interlanguage links)
    text: str           # display text
    fragment: str | None = None   # section anchor ("2012 in UFC#UFC 149" -> "UFC 149"), else None


_DISAMBIG_SUFFIX_RE = re.compile(r"\s*\((?:[^()]*\b(?:fighter|mma|martial art\w*|wrestler|boxer|kickboxer|judoka|"
                                 r"born \d{4}|athlete|footballer)\b[^()]*)\)\s*$", re.I)


def _clean_title(title: str) -> str:
    t = title.strip().lstrip(":").replace("_", " ")
    t = re.sub(r"\s+", " ", t)
    return t[:1].upper() + t[1:] if t else t


def iter_links(wikitext: str | Any) -> list[Link]:
    """Article links in document order (incl. links inside templates such as ``{{nowrap|[[X]]}}``)."""
    code = wikitext if hasattr(wikitext, "nodes") else mwparserfromhell.parse(str(wikitext or ""))
    out: list[Link] = []

    def walk(nodes):
        for node in nodes:
            if isinstance(node, Wikilink):
                raw = str(node.title).strip()
                low = raw.lower().lstrip(":")
                if low.startswith(("file:", "image:", "category:", "wikt:", "wiktionary:", "commons:")):
                    continue
                title = _clean_title(raw.split("#", 1)[0]) if not raw.startswith("#") else None
                frag = raw.split("#", 1)[1].strip() or None if "#" in raw else None
                text = render_text(node.text) if node.text is not None else _DISAMBIG_SUFFIX_RE.sub("", _clean_title(raw))
                if text:
                    out.append(Link(title or None, text, frag))
            elif isinstance(node, Template):
                name = _tname(node)
                pos = [p for p in node.params if not p.showkey]
                if name in ("ill", "interlanguage link") and pos:
                    out.append(Link(None, render_text(pos[0].value)))
                    continue
                if name == "sortname" and len(pos) >= 2:
                    text = f"{render_text(pos[0].value)} {render_text(pos[1].value)}".strip()
                    nolink = _named(node, "nolink")
                    target = render_text(pos[2].value) if len(pos) >= 3 and str(pos[2].value).strip() else text
                    out.append(Link(None if nolink else _clean_title(target), text))
                    continue
                if name in _FLAG_TEMPLATES or name.startswith("cite"):
                    continue
                for p in node.params:
                    walk(p.value.nodes)
            elif isinstance(node, Tag) and node.contents is not None and str(node.tag).lower() != "ref":
                walk(node.contents.nodes)

    walk(code.nodes)
    return out


def flag_codes(wikitext: str | Any) -> list[str]:
    """Raw country codes/names of flag templates in a fragment (``{{flagicon|FRA}}`` -> ``['FRA']``)."""
    code = wikitext if hasattr(wikitext, "nodes") else mwparserfromhell.parse(str(wikitext or ""))
    found: list[tuple[int, str]] = []   # (position in source, code) so templates and images keep document order
    src = str(code)
    for t in code.filter_templates(recursive=True):
        name = _tname(t)
        pos = _positional(t)
        if name in _FLAG_TEMPLATES or name.startswith("flagicon"):
            if pos:
                found.append((src.find(str(t)), pos[0]))
        elif name in _FLAG_ATHLETE and len(pos) >= 2:
            found.append((src.find(str(t)), pos[1]))
    for link in code.filter_wikilinks(recursive=True):   # [[File:Flag of Bosnia and Herzegovina.svg|24px]]
        m = _FLAG_FILE_RE.match(str(link.title).strip())
        if m:
            found.append((src.find(str(link)), m.group(1).replace("_", " ").strip()))
    return [c for _, c in sorted(found, key=lambda x: x[0])]


_FLAG_FILE_RE = re.compile(r"^:?(?:File|Image)\s*:\s*Flag[ _]of[ _](.+?)\.(?:svg|png|gif|jpe?g)$", re.I)


# Non-standard codes that Wikipedia itself defines as aliases: each "Template:Country data <CODE>"
# is a redirect to the named country's data template, i.e. the page *renders* that flag. Verified
# against the live API on 2026-11-09. This is a lookup of Wikipedia's own definition, not a guess.
WIKI_FLAG_ALIASES: dict[str, str] = {
    "JAP": "Japan",
    "SER": "Serbia",
    "SWI": "Switzerland",
    "LIT": "Lithuania",
    "MLD": "Moldova",
    "BLZ": "Belize",
}


def nationality_from_flags(codes: list[str], context: str = "") -> str | None:
    """Canonical country of the first flag code; unknown codes -> None (logged, never guessed)."""
    for c in codes:
        c = c.strip()
        if not c:
            continue
        country = canonical_country(c) or canonical_country(WIKI_FLAG_ALIASES.get(c.upper()))
        if country is None:
            log.debug("wikipedia: unknown flag code %r%s -> nationality None", c, f" ({context})" if context else "")
        return country
    return None


# --------------------------------------------------------------------------- dates
def _ymd(y: str, m: str, d: str) -> str | None:
    try:
        yy = int(re.sub(r"\D", "", y))
        ms = m.strip().lower().rstrip(".")
        if ms.isdigit():
            mm = int(ms)
        else:
            mm = _MONTHS.get(ms) or _MONTH_ABBR.get(ms[:4] if ms.startswith("sept") else ms[:3])
        dd = int(re.sub(r"\D", "", d))
        if not mm:
            return None
        return date(yy, mm, dd).isoformat()
    except (ValueError, TypeError):
        return None


def strict_date(text: str | None) -> str | None:
    """Parse a full calendar date (year, month AND day must be present). Never fills in missing parts."""
    if not text:
        return None
    s = re.sub(r"\s+", " ", str(text).replace(",", " ").replace("\xa0", " ")).strip()
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if m:
        return _ymd(m.group(1), m.group(2), m.group(3))
    m = re.search(r"\b([A-Za-z]{3,9})\.? (\d{1,2}) (\d{4})\b", s)        # November 14 2026
    if m and _ymd(m.group(3), m.group(1), m.group(2)):
        return _ymd(m.group(3), m.group(1), m.group(2))
    m = re.search(r"\b(\d{1,2}) ([A-Za-z]{3,9})\.? (\d{4})\b", s)        # 14 November 2026
    if m and _ymd(m.group(3), m.group(2), m.group(1)):
        return _ymd(m.group(3), m.group(2), m.group(1))
    m = re.search(r"\b(\d{4}) ([A-Za-z]{3,9}|\d{1,2})\.? (\d{1,2})\b", s)  # 2026 Nov 14
    if m:
        return _ymd(m.group(1), m.group(2), m.group(3))
    return None


def template_date(t: Template) -> str | None:
    """Date of ``{{dts|2027|Feb|7}}`` / ``{{start date|2026|11|14}}`` / ``{{dts|2027-02-07}}``."""
    pos = [p for p in _positional(t) if p]
    if len(pos) >= 3 and re.fullmatch(r"\d{3,4}", pos[0]):
        return _ymd(pos[0], pos[1], pos[2])
    if pos:
        return strict_date(" ".join(pos))
    return None


def cell_date(wikitext: str) -> str | None:
    code = mwparserfromhell.parse(wikitext or "")
    for t in code.filter_templates(recursive=True):
        if _tname(t) in ("dts", "start date", "start date and age", "date", "end date"):
            d = template_date(t)
            if d:
                return d
    return strict_date(render_text(code))


# --------------------------------------------------------------------------- wikitables
_ATTR_RE = re.compile(r"([A-Za-z][\w-]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s\"'|]+)")
_LEADING_ATTRS_RE = re.compile(
    r"^\s*((?:(?:rowspan|colspan|style|align|valign|class|scope|width|bgcolor|data-sort-value|nowrap)\s*=\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s\"'|{]+)\s*)+)(?=\{\{)", re.I)


@dataclass
class Cell:
    raw: str
    is_header: bool
    attrs: dict[str, str] = field(default_factory=dict)
    _text: str | None = None

    @property
    def rowspan(self) -> int:
        return _span(self.attrs.get("rowspan"))

    @property
    def colspan(self) -> int:
        return _span(self.attrs.get("colspan"))

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = render_text(self.raw)
        return self._text

    def links(self) -> list[Link]:
        return iter_links(self.raw)

    def flags(self) -> list[str]:
        return flag_codes(self.raw)


def _span(v: str | None) -> int:
    if not v:
        return 1
    m = re.match(r"\s*(\d+)", v)
    return max(1, min(int(m.group(1)), 100)) if m else 1


@dataclass
class Table:
    attrs: str
    caption: str | None
    rows: list[list[Cell]]
    start_line: int = 0


def _split_top(s: str, sep: str) -> list[str]:
    """Split on ``sep`` outside [[..]], {{..}} and <tag> brackets."""
    parts, buf, i, sq, cu, n = [], [], 0, 0, 0, len(s)
    while i < n:
        if s.startswith("[[", i):
            sq += 1; buf.append("[["); i += 2; continue
        if s.startswith("]]", i) and sq:
            sq -= 1; buf.append("]]"); i += 2; continue
        if s.startswith("{{", i):
            cu += 1; buf.append("{{"); i += 2; continue
        if s.startswith("}}", i) and cu:
            cu -= 1; buf.append("}}"); i += 2; continue
        if not sq and not cu and s.startswith(sep, i):
            parts.append("".join(buf)); buf = []; i += len(sep); continue
        buf.append(s[i]); i += 1
    parts.append("".join(buf))
    return parts


def _parse_attrs(s: str) -> dict[str, str]:
    return {m.group(1).lower(): m.group(2).strip("\"'") for m in _ATTR_RE.finditer(s or "")}


def _make_cell(piece: str, is_header: bool) -> Cell:
    parts = _split_top(piece, "|")
    attrs: dict[str, str] = {}
    content = piece
    if len(parts) >= 2 and "[[" not in parts[0] and "{{" not in parts[0] and (
            _ATTR_RE.search(parts[0]) or not parts[0].strip()):
        attrs = _parse_attrs(parts[0])
        content = "|".join(parts[1:])
    else:
        m = _LEADING_ATTRS_RE.match(piece)   # e.g. "rowspan=3 {{n/a}}" (template supplies the pipe)
        if m:
            attrs = _parse_attrs(m.group(1))
            content = piece[m.end():]
    return Cell(raw=content.strip(), is_header=is_header, attrs=attrs)


def parse_tables(text: str) -> list[Table]:
    """Parse all top-level ``{| ... |}`` wikitables of ``text`` (nested tables stay inside their cell)."""
    tables: list[Table] = []
    cur: Table | None = None
    row: list[Cell] | None = None
    last: Cell | None = None
    in_caption = False
    caption_parts: list[str] = []
    depth = 0
    for lineno, line in enumerate(text.split("\n")):
        s = line.strip()
        if cur is None:
            if s.startswith("{|"):
                cur = Table(attrs=s[2:].strip(), caption=None, rows=[], start_line=lineno)
                row, last, in_caption, caption_parts, depth = None, None, False, [], 0
            continue
        if depth > 0:  # inside a nested table: keep raw text in the current cell
            if s.startswith("{|"):
                depth += 1
            elif s.startswith("|}"):
                depth -= 1
            if last is not None:
                last.raw += "\n" + line
                last._text = None
            continue
        if s.startswith("{|"):
            depth = 1
            if last is not None:
                last.raw += "\n" + line
                last._text = None
            continue
        if s.startswith("|}"):
            if row:
                cur.rows.append(row)
            cur.caption = "\n".join(caption_parts).strip() or None
            tables.append(cur)
            cur = None
            continue
        if s.startswith("|+"):
            in_caption, last = True, None
            cap = s[2:]
            parts = _split_top(cap, "|")
            if len(parts) >= 2 and _ATTR_RE.search(parts[0]) and "[[" not in parts[0]:
                cap = "|".join(parts[1:])
            caption_parts.append(cap)
            continue
        if s.startswith("|-"):
            in_caption = False
            if row:
                cur.rows.append(row)
            row, last = [], None
            continue
        if s.startswith("!") or s.startswith("|"):
            in_caption = False
            if row is None:
                row = []
            header = s.startswith("!")
            body = s[1:]
            pieces = _split_top(body, "||")
            if header:
                pieces = [p for chunk in pieces for p in _split_top(chunk, "!!")]
            for p in pieces:
                last = _make_cell(p, header)
                row.append(last)
            continue
        # continuation line
        if in_caption:
            caption_parts.append(line)
        elif last is not None:
            last.raw += "\n" + line
            last._text = None
    if cur is not None:  # unterminated table: keep what we have
        if row:
            cur.rows.append(row)
        cur.caption = "\n".join(caption_parts).strip() or None
        tables.append(cur)
    return tables


@dataclass
class Grid:
    labels: list[str]                 # per column: lower-case header path, e.g. "next fight / event"
    rows: list[list[Cell | None]]     # data rows, rowspan/colspan expanded (same Cell object repeated)
    origin: list[list[bool]]          # True where the cell starts (False = carried by rowspan/colspan)


def table_grid(table: Table) -> Grid:
    """Expand rowspan/colspan; split header rows (all-``!`` rows before the first data row) from data rows."""
    expanded: list[list[Cell | None]] = []
    origins: list[list[bool]] = []
    carry: dict[int, tuple[Cell, int]] = {}
    for cells in table.rows:
        out: list[Cell | None] = []
        org: list[bool] = []
        col = 0

        def fill_carry():
            nonlocal col
            while col in carry:
                c, rem = carry[col]
                out.append(c)
                org.append(False)
                if rem <= 1:
                    del carry[col]
                else:
                    carry[col] = (c, rem - 1)
                col += 1

        for cell in cells:
            fill_carry()
            for k in range(cell.colspan):
                out.append(cell)
                org.append(k == 0)
                if cell.rowspan > 1:
                    carry[col] = (cell, cell.rowspan - 1)
                col += 1
        fill_carry()
        while carry and col <= max(carry):
            if col in carry:
                fill_carry()
            else:
                out.append(None)
                org.append(False)
                col += 1
        expanded.append(out)
        origins.append(org)
    # header rows = leading rows made only of header cells
    n_header = 0
    for cells, row in zip(table.rows, expanded):
        if cells and all(c.is_header for c in cells):
            n_header += 1
        else:
            break
    ncols = max((len(r) for r in expanded), default=0)
    labels = []
    for ci in range(ncols):
        path: list[str] = []
        for r in expanded[:n_header]:
            if ci < len(r) and r[ci] is not None:
                t = r[ci].text.lower().strip()
                if t and (not path or path[-1] != t):
                    path.append(t)
        labels.append(" / ".join(path))
    data = expanded[n_header:]
    return Grid(labels=labels, rows=[r + [None] * (ncols - len(r)) for r in data],
                origin=[o + [False] * (ncols - len(o)) for o in origins[n_header:]])


# --------------------------------------------------------------------------- sections
_HEADING_RE = re.compile(r"^(={1,6})\s*(.+?)\s*\1\s*$")


@dataclass
class Section:
    level: int
    title: str              # rendered heading text
    path: list[str]         # rendered titles of ancestors + self
    body: str               # text up to the next heading (any level)


def split_sections(text: str) -> list[Section]:
    """Heading tree of a page; the lead (before the first heading) is a level-0 section."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    cur = Section(0, "", [], "")
    buf: list[str] = []
    for line in text.split("\n"):
        m = _HEADING_RE.match(line.strip()) if line.startswith("=") else None
        if m:
            cur.body = "\n".join(buf)
            sections.append(cur)
            buf = []
            level = len(m.group(1))
            title = render_text(m.group(2))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            cur = Section(level, title, [t for _, t in stack], "")
        else:
            buf.append(line)
    cur.body = "\n".join(buf)
    sections.append(cur)
    return sections


def _tables_and_prose(body: str) -> tuple[list[Table], str]:
    """Tables of a section + the prose outside them."""
    tables = parse_tables(body)
    prose_lines, depth = [], 0
    for line in body.split("\n"):
        s = line.strip()
        if s.startswith("{|"):
            depth += 1
            continue
        if depth and s.startswith("|}"):
            depth -= 1
            continue
        if depth == 0:
            prose_lines.append(line)
    return tables, "\n".join(prose_lines)


# --------------------------------------------------------------------------- rankings
_TBD_RE = re.compile(r"^\s*(?:tbd|tba|t\.b\.d\.?|to be (?:determined|announced)|n/?a|none|[-–—]+|\?)?\s*\.?\s*$", re.I)
_CHAMP_LINE_RE = re.compile(r"(?i)\b(interim\s+)?champion\s*:\s*(.*)$")
_EVENT_HINT_RE = re.compile(r"\b(UFC|Fight Night|TUF|Ultimate Fighter|Noche|Freedom|Road to|Contender)\b", re.I)


def _division_of(section: Section) -> tuple[str | None, str | None]:
    """(canonical division, system) for a rankings section, from its own heading and its ancestors."""
    titles = section.path
    womens = any("women" in t.lower() for t in titles[:-1])
    div = canonical_division(section.title, womens_hint=womens) if section.title else None
    if div and div not in DIVISIONS and div not in P4P_DIVISIONS:
        div = None   # catch weight / open weight are not ranking divisions
    if div == "P4P" and womens:
        div = "Women's P4P"
    system = None
    for t in reversed(titles):
        low = t.lower()
        if re.search(r"\bmeta\b", low):
            system = "meta"
            break
        if re.search(r"\bmedia\b", low):
            system = "media"
            break
    return div, system


def _parse_rank(text: str) -> tuple[int | None, bool, bool]:
    """Rank cell text -> (rank, is_champion, is_interim). Unrecognised -> (None, False, False)."""
    t = re.sub(r"[\s'\"*]", " ", text).strip().upper()
    t = re.sub(r"\s+", " ", t)
    if t in ("C", "CHAMPION", "(C)", "CHAMP"):
        return 0, True, False
    if t in ("IC", "INTERIM CHAMPION", "INTERIM", "(IC)", "INTERIM CHAMP"):
        return 0, True, True
    m = re.fullmatch(r"(?:T|=|T-)?\s*(\d{1,2})\s*(?:T|=|\(T\))?", t)
    if m:
        r = int(m.group(1))
        if 1 <= r <= 20:
            return r, False, False
    return None, False, False


def _find_col(labels: list[str], pred) -> int | None:
    for i, lab in enumerate(labels):
        if pred(lab):
            return i
    return None


def _leaf(label: str) -> str:
    return label.split(" / ")[-1].strip() if label else ""


def _group(label: str) -> str:
    return label.split(" / ")[0].strip() if label else ""


def _clean_record(text: str) -> str | None:
    t = re.sub(r"\s+", " ", text.replace("–", "–")).strip().strip("[]")
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    return t or None


def _fighter_from(cell: Cell | None) -> tuple[str | None, str | None]:
    """(display name, wiki title) of the fighter in a cell: first article link, else plain text."""
    if cell is None:
        return None, None
    for link in cell.links():
        name = link.text.strip()
        if name and not _TBD_RE.match(name) and name.lower() != "vacant":
            return name, link.title
    text = cell.text.strip()
    if text and not _TBD_RE.match(text) and "vacant" not in text.lower() and len(text) <= 60 and re.search(r"[^\W\d_]", text):
        return text, None
    return None, None


_DATE_TEXT_RE = re.compile(r"\b(?:[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]{2,8} \d{4}|\d{4}-\d{2}-\d{2})\b")
_NOT_EVENT_LINK_RE = re.compile(r"championship|title|champion\b|ranking", re.I)


def _is_event_name(text: str, title: str | None = None) -> bool:
    """Does a link / plain text look like the name of an event (``UFC 266``, ``UFC Fight Night 298``)?"""
    if not text or _TBD_RE.match(text):
        return False
    if (title or "").lower() in ("to be determined", "to be announced", "tba", "tbd"):
        return False
    probe = f"{text} {title or ''}"
    return bool(_EVENT_HINT_RE.search(probe)) and not _NOT_EVENT_LINK_RE.search(probe)


def _parse_next_fight_text(cell: Cell) -> tuple[str | None, str | None, str | None]:
    """Single "Next fight" column (2021 layouts) -> (event, opponent, note).

    Seen formats: ``vs. [[X]] ([[UFC 265]])``, ``{{flagicon|USA}} [[X]] ([[UFC 266]] - September 25, 2021)``,
    ``[[X]] — ([[TBA]])`` and free-text notes (injury, suspension...). The fight date is not a note.
    """
    text = cell.text
    if _TBD_RE.match(text):
        return None, None, None
    event = opponent = None
    for link in cell.links():
        if event is None and _is_event_name(link.text, link.title):
            event = link.text
        elif opponent is None and not _TBD_RE.match(link.text) and (link.title or "").lower() not in (
                "to be determined", "to be announced") and not _NOT_EVENT_LINK_RE.search(link.title or link.text) \
                and not _EVENT_HINT_RE.search(link.text):
            opponent = link.text
    if opponent is None:
        m = re.search(r"\bvs\.?\s+([^()]+?)\s*(?:\(|$)", text, re.I)
        if m and not _TBD_RE.match(m.group(1)):
            opponent = m.group(1).strip()
    if event is None and opponent is None:
        return None, None, text
    note = None
    rest = re.sub(r"\bvs\.?", "", text, flags=re.I)
    for v in (event, opponent):
        if v:
            rest = rest.replace(v, "")
    rest = _DATE_TEXT_RE.sub("", rest)
    rest = re.sub(r"\b(?:TBA|TBD)\b", "", rest)
    rest = re.sub(r"[()\s,;–—-]+", " ", rest).strip()
    if rest and not _TBD_RE.match(rest):
        note = text
    return event, opponent, note


def _next_fight(row: list[Cell | None], ev_col: int | None, opp_col: int | None,
                single_col: int | None) -> tuple[str | None, str | None, str | None]:
    if ev_col is not None or opp_col is not None:
        ev = row[ev_col] if ev_col is not None else None
        op = row[opp_col] if opp_col is not None else None
        if ev is not None and ev is op:  # colspan=2 cell: TBD or a note such as "(March 7, 2026) – Eye surgery"
            if _TBD_RE.match(ev.text):
                return None, None, None
            return _parse_next_fight_text(ev)
        event = note = opponent = None
        if ev is not None and not _TBD_RE.match(ev.text):
            links = ev.links()
            if links and (links[0].title or "").lower() not in ("to be determined", "to be announced"):
                event = links[0].text
            elif _is_event_name(ev.text):   # not-yet-created article, e.g. plain "UFC Fight Night 298"
                event = ev.text
            else:
                note = ev.text
        if op is not None and not _TBD_RE.match(op.text):
            name, _ = _fighter_from(op)
            opponent = name
        return event, opponent, note
    if single_col is not None and row[single_col] is not None:
        return _parse_next_fight_text(row[single_col])
    return None, None, None


def _entry(division, system, rank, is_champion, is_interim, name, title, nationality, record,
           ev=None, opp=None, note=None) -> dict[str, Any]:
    return {
        "division": division, "rank": rank, "is_champion": bool(is_champion), "is_interim": bool(is_interim),
        "fighter_name": name, "wiki_title": title, "nationality": nationality, "record_text": record,
        "next_fight_event": ev, "next_fight_opponent": opp, "note": note, "system": system,
    }


def _champion_lines(text: str, division: str, system: str | None) -> list[dict[str, Any]]:
    """``'''Champion: {{flagicon|USA}} [[Stipe Miocic]] [18-2]'''`` lines (2017-2020 layouts)."""
    out = []
    for line in text.split("\n"):
        plain = render_text(line)
        m = _CHAMP_LINE_RE.search(plain)
        if not m:
            continue
        rest = m.group(2).strip()
        if not rest or rest.lower().startswith(("vacant", "none", "tbd")):
            continue
        links = iter_links(line)
        if not links:
            continue
        link = links[0]
        if (link.title or "").lower().startswith(("list of ufc champions", "ufc ")) and len(links) > 1:
            link = links[1]
        after = plain.split(link.text, 1)[1] if link.text in plain else ""
        rec = None
        mm = re.match(r"\s*[\[(](.*)[\])]\s*$", after)
        if mm:
            rec = _clean_record(mm.group(1))
        nat = nationality_from_flags(flag_codes(line), link.text)
        out.append(_entry(division, system, 0, True, bool(m.group(1)), link.text, link.title, nat, rec))
    return out


def _parse_rank_table(table: Table, division: str, system: str | None) -> list[dict[str, Any]]:
    grid = table_grid(table)
    if not grid.rows:
        return []
    labels = grid.labels
    rank_col = _find_col(labels, lambda l: _leaf(l) in ("rank", "#", "no.", "pos.", "position"))
    if rank_col is None:
        rank_col = 0
    fighter_col = _find_col(labels, lambda l: re.fullmatch(r"(fighter|name|athlete)s?", _leaf(l)) is not None
                            and "last" not in _group(l) and "next" not in _group(l))
    record_col = _find_col(labels, lambda l: _leaf(l).startswith("record") or _leaf(l) in ("w–l", "w-l"))
    iso_col = _find_col(labels, lambda l: _leaf(l) in ("iso", "nat.", "nat", "country", "nationality", "flag"))
    nf_event = _find_col(labels, lambda l: "next" in _group(l) and _leaf(l) == "event")
    nf_opp = _find_col(labels, lambda l: "next" in _group(l) and _leaf(l) == "opponent")
    nf_single = None
    if nf_event is None and nf_opp is None:
        nf_single = _find_col(labels, lambda l: l.startswith("next fight") or l == "next bout")
    p4p = division in P4P_DIVISIONS
    # columns that describe *another* fighter (last / next opponent): their flags are never the
    # ranked fighter's nationality
    foreign_cols = {i for i, lab in enumerate(labels)
                    if re.search(r"\b(?:next|last|previous|opponent)\b", lab)}
    if nf_single is not None:
        foreign_cols.add(nf_single)
    out: list[dict[str, Any]] = []
    for row in grid.rows:
        rcell = row[rank_col] if rank_col < len(row) else None
        if rcell is None:
            continue
        rank, champ, interim = _parse_rank(rcell.text)
        if rank is None:
            continue
        if p4p and champ:
            continue   # P4P lists have no champion
        fi = fighter_col
        fcell = row[fighter_col] if fighter_col is not None else None
        if fighter_col is None:
            # first cell after the rank cell that names a fighter
            for ci in range(rank_col + 1, len(row)):
                c = row[ci]
                if c is not None and c is not rcell and _fighter_from(c)[0] and c.links():
                    fcell, fi = c, ci
                    break
        name, title = _fighter_from(fcell)
        if not name:
            continue
        flags = []
        if iso_col is not None and row[iso_col] is not None:
            flags = row[iso_col].flags()
        if not flags and fcell is not None:
            flags = fcell.flags()
        if not flags and fi is not None:
            # a flag in its own unlabeled cell between the rank and the fighter cell; never one from
            # the cells after the fighter (last/next opponent, whose flag is someone else's)
            for ci in range(min(rank_col, fi) + 1, fi):
                c = row[ci] if ci < len(row) else None
                if c is not None and c is not rcell and c is not fcell and ci not in foreign_cols:
                    flags = c.flags()
                    if flags:
                        break
        nat = nationality_from_flags(flags, name)
        record = None
        if record_col is not None and row[record_col] is not None:
            record = _clean_record(row[record_col].text)
        if not p4p and not champ:
            # 2017-2019 layouts mark an interim champion inside a contender row ("Interim Champion")
            for c in row:
                if c is not None and c is not rcell and c is not fcell and \
                        re.fullmatch(r"\(?interim champion\)?|\(?ic\)?", c.text.strip(), re.I):
                    rank, champ, interim = 0, True, True
                    break
        ev, opp, note = _next_fight(row, nf_event, nf_opp, nf_single)
        out.append(_entry(division, system, rank, champ, interim, name, title, nat, record, ev, opp, note))
    return out


def parse_rankings_wikitext(wikitext: str) -> list[dict[str, Any]]:
    """Parse a revision of "UFC rankings" into RankingEntry dicts (+ ``system`` key).

    Raises ParseError when no ranking table could be found at all.
    """
    if not wikitext or not wikitext.strip():
        raise ParseError("Empty rankings wikitext", component=COMPONENT)
    text = strip_refs_and_comments(wikitext)
    entries: list[dict[str, Any]] = []
    for sec in split_sections(text):
        division, system = _division_of(sec)
        tables, prose = _tables_and_prose(sec.body)
        if division is None:
            # layout fallback: a division named in a table caption
            for tb in tables:
                cap_div = canonical_division(render_text(tb.caption or "")) if tb.caption else None
                if cap_div in DIVISIONS:
                    entries.extend(_section_entries([tb], "", cap_div, system))
            continue
        entries.extend(_section_entries(tables, prose, division, system))
    if not entries:
        raise ParseError("No ranking tables found in the rankings page (layout changed?)", component=COMPONENT,
                         hint="Expected sections named after divisions containing wikitables with a Rank column.")
    return entries


def _section_entries(tables: list[Table], prose: str, division: str, system: str | None) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if division not in P4P_DIVISIONS:
        found.extend(_champion_lines(prose, division, system))
        for tb in tables:
            if tb.caption:
                found.extend(_champion_lines(tb.caption, division, system))
    for tb in tables:
        found.extend(_parse_rank_table(tb, division, system))
    # de-duplicate (same fighter at the same rank, e.g. champion line + "C" row)
    seen: dict[tuple, dict[str, Any]] = {}
    out = []
    for e in found:
        key = (e["system"], e["division"], e["rank"], normalize_name(e["fighter_name"]))
        if key in seen:
            prev = seen[key]
            for k in ("wiki_title", "nationality", "record_text", "next_fight_event", "next_fight_opponent", "note"):
                if prev.get(k) is None and e.get(k) is not None:
                    prev[k] = e[k]
            prev["is_interim"] = prev["is_interim"] or e["is_interim"]
            continue
        seen[key] = e
        out.append(e)
    return out


_LABEL_PATTERNS = [
    re.compile(r"(Rankings (?:were )?(?:released|updated|current) (?:on|as of) ([A-Z][a-z]+\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]+ \d{4}))"),
    re.compile(r"(Last [Uu]pdate[^:\n]{0,40}:\s*([A-Z][a-z]+\.? \d{1,2},? \d{4}))"),
    re.compile(r"((?:[Uu]p-to-date|[Cc]urrent|[Aa]ccurate) as of ([A-Z][a-z]+\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]+ \d{4}))"),
    re.compile(r"((?:Updated|Last updated) (?:on )?([A-Z][a-z]+\.? \d{1,2},? \d{4}))"),
]


def parse_rankings_label(wikitext: str) -> str | None:
    """Human label of the rankings release, e.g. "Rankings released on October 31, 2026".

    When several sections carry different dates the most recent one is returned.
    """
    if not wikitext:
        return None
    text = render_text(strip_refs_and_comments(wikitext)[:400000])
    best: tuple[str, str] | None = None
    for pat in _LABEL_PATTERNS:
        for m in pat.finditer(text):
            d = strict_date(m.group(2))
            if d and (best is None or d > best[0]):
                best = (d, m.group(1).strip())
    return best[1] if best else None


def rankings_label_date(label: str | None) -> str | None:
    """ISO date contained in a rankings label (None if absent)."""
    return strict_date(label) if label else None


def validate_rankings(entries: list[dict[str, Any]]) -> list[str]:
    """Plausibility checks; ``[]`` means plausible.

    Per ranking system: >= 8 weight divisions, >= 2/3 of them with >= 10 ranked contenders,
    <= 2 champions (undisputed + interim) per division, champions found in >= half of the
    divisions, no rank shared by more than 3 fighters, clean names.
    """
    problems: list[str] = []
    if not entries:
        return ["no ranking entries parsed"]
    by_system: dict[Any, list[dict[str, Any]]] = {}
    for e in entries:
        by_system.setdefault(e.get("system"), []).append(e)
    for system, ents in by_system.items():
        tag = f"[{system}] " if system else ""
        divs: dict[str, list[dict[str, Any]]] = {}
        for e in ents:
            divs.setdefault(e["division"], []).append(e)
        weight_divs = {d: v for d, v in divs.items() if d in DIVISIONS}
        if len(weight_divs) < 8:
            problems.append(f"{tag}only {len(weight_divs)} weight divisions parsed (expected >= 8)")
        if weight_divs:
            full = [d for d, v in weight_divs.items() if sum(1 for e in v if e["rank"] >= 1) >= 10]
            if len(full) < (2 * len(weight_divs)) / 3:
                problems.append(f"{tag}only {len(full)}/{len(weight_divs)} divisions have >= 10 ranked fighters")
            with_champ = [d for d, v in weight_divs.items() if any(e["rank"] == 0 for e in v)]
            if len(with_champ) < len(weight_divs) / 2:
                problems.append(f"{tag}champions found in only {len(with_champ)}/{len(weight_divs)} divisions")
        for d, v in divs.items():
            champs = [e for e in v if e["rank"] == 0]
            if d in P4P_DIVISIONS and champs:
                problems.append(f"{tag}{d}: pound-for-pound list has a champion row")
            if len(champs) > 2:
                problems.append(f"{tag}{d}: {len(champs)} champions ({', '.join(e['fighter_name'] for e in champs)})")
            if sum(1 for e in champs if not e["is_interim"]) > 1:
                problems.append(f"{tag}{d}: more than one undisputed champion")
            counts: dict[int, int] = {}
            for e in v:
                counts[e["rank"]] = counts.get(e["rank"], 0) + 1
            crowded = [r for r, c in counts.items() if r > 0 and c > 3]
            if crowded:
                problems.append(f"{tag}{d}: rank(s) {crowded} shared by more than 3 fighters")
            if any(e["rank"] > 16 for e in v):
                problems.append(f"{tag}{d}: rank above 16")
        bad = [e["fighter_name"] for e in ents if not e["fighter_name"] or re.search(r"[\[\]{}|<>=]", e["fighter_name"])]
        if bad:
            problems.append(f"{tag}{len(bad)} fighter names contain markup, e.g. {bad[0]!r}")
    return problems


# --------------------------------------------------------------------------- events list
def _col(labels: list[str], *names: str) -> int | None:
    for n in names:
        i = _find_col(labels, lambda l, n=n: _leaf(l) == n or _leaf(l).startswith(n))
        if i is not None:
            return i
    return None


def _event_from_row(row: list[Cell | None], cols: dict[str, int | None], status: str) -> dict[str, Any] | None:
    ec = cols["event"]
    cell = row[ec] if ec is not None and ec < len(row) else None
    if cell is None:
        return None
    links = cell.links()
    if links:
        name, wiki_title = links[0].text, links[0].title
        if links[0].fragment:
            # "[[2012 in UFC#UFC 149|UFC 149: ...]]" / "[[The Ultimate Fighter: X#Finale|...]]": the event has
            # no article of its own; the linked page is a year / season overview, not the event.
            wiki_title = None
    else:
        name, wiki_title = cell.text, None
    name = re.sub(r"\s+", " ", name or "").strip()
    if not name or _TBD_RE.match(name):
        return None
    dcell = row[cols["date"]] if cols["date"] is not None else None
    ev_date = cell_date(dcell.raw) if dcell is not None else None
    venue = None
    if cols["venue"] is not None and row[cols["venue"]] is not None:
        v = row[cols["venue"]].text
        venue = None if _TBD_RE.match(v) else v
    loc_raw = None
    if cols["location"] is not None and row[cols["location"]] is not None:
        lr = row[cols["location"]].text
        loc_raw = None if _TBD_RE.match(lr) else lr
    loc = parse_location(loc_raw) if loc_raw else {"city": None, "region": None, "country": None}
    st = status
    if any(c is not None and re.fullmatch(r"cancel+ed|postponed", c.text.strip(), re.I) for c in row):
        st = "cancelled"
    return {
        "name": name, "wiki_title": wiki_title, "espn_id": None, "date": ev_date, "venue": venue,
        "location_raw": loc_raw, "city": loc["city"], "region": loc["region"], "country": loc["country"],
        "status": st, "source": "wikipedia",
    }


def parse_events_list(wikitext: str) -> dict[str, list[dict[str, Any]]]:
    """Parse "List of UFC events" -> ``{"scheduled": [EventRecord], "past": [EventRecord]}``.

    Past events keep the table order (newest first); cancelled rows get ``status="cancelled"``.
    """
    text = strip_refs_and_comments(wikitext or "")
    out: dict[str, list[dict[str, Any]]] = {"scheduled": [], "past": []}
    for sec in split_sections(text):
        low = sec.title.lower()
        if "scheduled" in low or "upcoming" in low:
            kind, status = "scheduled", "scheduled"
        elif "past" in low or "completed" in low:
            kind, status = "past", "completed"
        else:
            continue
        for tb in parse_tables(sec.body):
            grid = table_grid(tb)
            cols = {
                "event": _col(grid.labels, "event"),
                "date": _col(grid.labels, "date"),
                "venue": _col(grid.labels, "venue", "arena"),
                "location": _col(grid.labels, "location", "city"),
            }
            if cols["event"] is None or cols["date"] is None:
                continue
            for row in grid.rows:
                rec = _event_from_row(row, cols, status)
                if rec:
                    out[kind].append(rec)
    if not out["scheduled"] and not out["past"]:
        raise ParseError("No events found in 'List of UFC events' (expected 'Scheduled events'/'Past events' tables)",
                         component=COMPONENT)
    if len(out["past"]) and sum(1 for e in out["past"] if e["date"]) < 0.9 * len(out["past"]):
        raise ParseError("Most past events have no parseable date (date format changed?)", component=COMPONENT,
                         details={"n_past": len(out["past"])})
    return out


# --------------------------------------------------------------------------- event cards
_TBA_NAME_RE = re.compile(r"^\s*(?:opponent\s+)?(?:tba|tbd|to be (?:announced|determined)|unknown|opponent)\s*$", re.I)
_CHAMP_MARK_RE = re.compile(r"\s*\((?:c|ic|interim c|champion|interim champion)\)\s*$", re.I)


def _bout_fighter(raw: str) -> tuple[str, dict[str, Any], bool]:
    """Fighter cell of a bout -> (display name, ref dict, is_tba)."""
    code = mwparserfromhell.parse(raw or "")
    text = render_text(code)
    is_champ = bool(re.search(r"\((?:c|ic)\)", text, re.I))
    text = _CHAMP_MARK_RE.sub("", text).strip()
    links = iter_links(code)
    title = None
    name = text
    if links:
        link = links[0]
        title = link.title
        name = _CHAMP_MARK_RE.sub("", link.text).strip()
    name = re.sub(r"\s+", " ", name).strip()
    is_tba = not name or bool(_TBA_NAME_RE.match(name))
    ref: dict[str, Any] = {"wiki_title": title}
    if is_champ:
        ref["is_champion"] = True
    return name or "TBA", ref, is_tba


_TITLE_NOTE_RE = re.compile(r"\bfor the\b.*\b(?:championship|title)\b", re.I)


def _is_title_note(notes: str) -> bool:
    """MMAevent bout notes such as "For the [[UFC Heavyweight Championship]]." (not tournaments)."""
    t = render_text(notes)
    # the symbolic "BMF" belt and tournament finals are not UFC divisional championships
    return bool(_TITLE_NOTE_RE.search(t)) and not re.search(
        r"tournament|ultimate fighter|road to ufc|contender|\bBMF\b|symbolic", t, re.I)


def _bout(order: int, weight: str, f1raw: str, rel: str, f2raw: str, section: str,
          main: bool, notes: str = "") -> dict[str, Any]:
    n1, r1, t1 = _bout_fighter(f1raw)
    n2, r2, t2 = _bout_fighter(f2raw)
    rel_t = render_text(rel).lower()
    winner = n1 if rel_t.startswith("def") and not (t1 or t2) else None
    return {
        "bout_order": order, "is_main_event": main, "weight_class": canonical_division(render_text(weight)),
        "scheduled_rounds": None, "fighter1_name": n1, "fighter2_name": n2, "fighter1_ref": r1, "fighter2_ref": r2,
        "winner_name": winner, "is_tba": bool(t1 or t2), "section": section,
        "is_title_bout": _is_title_note(notes) if notes else None,
    }


def _card_from_templates(code) -> list[dict[str, Any]]:
    """{{MMAevent card|Main card}} / {{MMAevent bout|weight|F1|def.|F2|method|round|time|notes}} in page order."""
    bouts: list[dict[str, Any]] = []
    section = "main card"
    for t in code.filter_templates(recursive=False):
        name = _tname(t)
        if name == "mmaevent card":
            pos = _positional(t)
            section = render_text(pos[0]).lower() if pos and pos[0] else section
        elif name == "mmaevent bout":
            pos = [str(p.value) for p in t.params if not p.showkey]
            if len(pos) < 4:
                continue
            notes = pos[7] if len(pos) >= 8 else ""
            b = _bout(len(bouts), pos[0], pos[1], pos[2], pos[3], section, False, notes)
            if b["is_title_bout"] is None:
                b["is_title_bout"] = False   # the template has a notes slot; empty notes = no title
            bouts.append(b)
    return bouts


def _card_from_tables(text: str) -> list[dict[str, Any]]:
    """Fallback for event articles that list results as a plain wikitable (weight | F1 | def. | F2 | ...)."""
    bouts: list[dict[str, Any]] = []
    section = "main card"
    for tb in parse_tables(text):
        for cells in tb.rows:
            if len(cells) == 1 and cells[0].colspan > 1:
                section = cells[0].text.lower() or section
                continue
            texts = [c.text for c in cells]
            rel_i = next((i for i, x in enumerate(texts)
                          if re.fullmatch(r"(def\.?|defeated|vs\.?)", x.strip(), re.I)), None)
            if rel_i is None or rel_i < 2 or rel_i + 1 >= len(cells):
                continue
            notes = cells[-1].raw if len(cells) > rel_i + 4 else ""
            bouts.append(_bout(len(bouts), cells[rel_i - 2].raw, cells[rel_i - 1].raw, cells[rel_i].raw,
                               cells[rel_i + 1].raw, section, False, notes))
    return bouts


_BULLET_BOUT_RE = re.compile(r"^\*+\s*(?:(?P<wc>[^:]{3,60}?)\s*(?:bout)?\s*:\s*)?(?P<rest>.+\bvs\.?\s+.+)$", re.I)
_HEADLINE_RE = re.compile(r"\b(?:headline|headliner|main event)\b", re.I)
_NON_FIGHTER_LINK_RE = re.compile(
    r"championship|champion\b|federation|fighting|promotion|league|olymp|association|\(mma\)|^ufc\b|title|"
    r"weight class|judo|wrestling|jiu|boxing|kickboxing|grand prix|tournament|series|^list of|bellator|^pfl|^one ", re.I)


def _announced_bullets(text: str, start: int) -> list[dict[str, Any]]:
    """``*Bantamweight bout: Juan Díaz vs. [[Alateng Heili]]`` bullets."""
    out = []
    for line in text.split("\n"):
        m = _BULLET_BOUT_RE.match(line.strip())
        if not m:
            continue
        parts = re.split(r"\s+vs\.?\s+", m.group("rest"), maxsplit=1)
        if len(parts) != 2:
            continue
        b = _bout(start + len(out), m.group("wc") or "", parts[0], "vs.", parts[1], "announced", False)
        b["_headline"] = bool(_HEADLINE_RE.search(render_text(line)))
        out.append(b)
    return out


def _headline_from_prose(text: str) -> tuple[str, str, str | None] | None:
    """(fighter1 raw, fighter2 raw, weight) from a Background sentence such as
    "A heavyweight bout between [[Ciryl Gane]] and [[Josh Hokit]] is expected to headline the event."
    Only linked names are used (no free-text name extraction)."""
    for para in text.split("\n"):
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", para):
            plain = render_text(sent)
            if not _HEADLINE_RE.search(plain) or not re.search(r"\bbetween\b", plain, re.I):
                continue
            if re.search(r"\b(?:was|were|had been) (?:expected|scheduled)\b.*\b(?:but|however)\b|"
                         r"\b(?:cancel|scrapped|withdrew|pulled out|replaced)", plain, re.I):
                continue
            tail = sent[re.search(r"\bbetween\b", sent, re.I).end():]
            links = [l for l in iter_links(tail)
                     if l.title and not _NON_FIGHTER_LINK_RE.search(l.title)]
            if len(links) >= 2:
                return (f"[[{links[0].title}|{links[0].text}]]", f"[[{links[1].title}|{links[1].text}]]",
                        canonical_division(plain.split("between")[0]))
    return None


def _pair_key(b: dict[str, Any]) -> frozenset:
    return frozenset((normalize_name(b["fighter1_name"]), normalize_name(b["fighter2_name"])))


def parse_event_card(wikitext: str) -> list[dict[str, Any]]:
    """Bouts of an event article in card order (CardBout dicts + ``section`` / ``is_title_bout`` keys).

    * The first bout of the fight card ({{MMAevent bout}} templates under "Fight card"/"Results",
      or a results wikitable) is the main event.
    * Bullets under "Announced bouts" (not yet placed on the card) are appended after the card with
      ``section="announced"``.
    * A page without a card: the bout the Background section says will *headline* the event (linked
      names only) becomes the main event (``section="background"``), or an announced bullet that
      says so; otherwise no bout is flagged as main event.
    Returns ``[]`` for an event whose bouts have not been announced.
    """
    text = strip_refs_and_comments(wikitext or "")
    code = mwparserfromhell.parse(text)
    bouts = _card_from_templates(code)
    sections = split_sections(text)
    if not bouts:
        for sec in sections:
            if re.search(r"fight card|results", sec.title, re.I):
                bouts.extend(_card_from_tables(sec.body))
    if not bouts:
        # pre-2012 articles list the card as bullets: "===Main Card===" / "*Welterweight bout: [[A]] vs. [[B]]"
        for sec in sections:
            path = " / ".join(sec.path)
            if (re.search(r"fight card|results|main card|preliminary card|undercard", path, re.I)
                    and not re.search(r"announced|scheduled bouts|cancel|scrapped|background", path, re.I)):
                for b in _announced_bullets(sec.body, len(bouts)):
                    b["section"] = "card"
                    b.pop("_headline", None)
                    bouts.append(b)
    if bouts:
        bouts[0]["is_main_event"] = True
    announced: list[dict[str, Any]] = []
    for sec in sections:
        if re.search(r"announced bouts|scheduled bouts|announced fights", sec.title, re.I):
            announced.extend(_announced_bullets(sec.body, len(bouts) + len(announced)))
    if not bouts:
        main = next((b for b in announced if b.get("_headline")), None)
        if main is None:
            bg = "\n".join(s.body for s in sections if re.search(r"background", s.title, re.I))
            hl = _headline_from_prose(bg)
            if hl:
                cand = _bout(0, hl[2] or "", hl[0], "vs.", hl[1], "background", True)
                main = next((b for b in announced if _pair_key(b) == _pair_key(cand)), None)
                if main is None:
                    bouts.append(cand)
        if main is not None:
            announced.remove(main)
            main["is_main_event"] = True
            bouts.insert(0, main)
    on_card = {_pair_key(b) for b in bouts}
    for b in announced:
        if _pair_key(b) not in on_card:
            on_card.add(_pair_key(b))
            bouts.append(b)
    for i, b in enumerate(bouts):
        b.pop("_headline", None)
        b["bout_order"] = i
    return bouts


# --------------------------------------------------------------------------- pageviews
def parse_pageviews_json(data: Any) -> list[dict[str, Any]]:
    """Wikimedia per-article monthly response -> ``[{"month": "YYYY-MM", "views": int}]`` (sorted)."""
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ParseError("Unexpected pageviews response (no 'items' list)", component=COMPONENT,
                         details={"keys": list(data)[:10] if isinstance(data, dict) else type(data).__name__})
    out: dict[str, int] = {}
    for it in data["items"]:
        ts = str(it.get("timestamp", ""))
        views = it.get("views")
        if not re.fullmatch(r"\d{10}", ts) or not isinstance(views, int) or views < 0:
            raise ParseError(f"Malformed pageviews item: {it!r}", component=COMPONENT)
        out[f"{ts[:4]}-{ts[4:6]}"] = out.get(f"{ts[:4]}-{ts[4:6]}", 0) + views
    return [{"month": m, "views": v} for m, v in sorted(out.items())]


__all__ = [
    "strip_refs_and_comments", "render_text", "iter_links", "flag_codes", "nationality_from_flags",
    "strict_date", "cell_date", "parse_tables", "table_grid", "split_sections",
    "parse_rankings_wikitext", "parse_rankings_label", "rankings_label_date", "validate_rankings",
    "parse_events_list", "parse_event_card", "parse_pageviews_json", "Link", "Cell", "Table", "Grid", "Section",
]
