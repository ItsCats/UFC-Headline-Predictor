"""Link-preview images (Open Graph / Twitter cards) for event and fight pages: a 1200x630 "pick card".

Shared links to /predictions/<event> and /fights/<bout> then show the matchup, the win probabilities and the pick
instead of the generic site image. Needs Pillow; without it (or without a usable font) pages keep the default image.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .logging_setup import get_logger

log = get_logger("og_images")

W, H = 1200, 630
BG, FG, MUTED, RED, GREY = (17, 17, 17), (255, 255, 255), (170, 170, 170), (210, 10, 10), (70, 70, 70)
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/Library/Fonts", "C:/Windows/Fonts"]


def _font(bold: bool, size: int):
    from PIL import ImageFont

    names = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf"]
    for d in FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


def _fit(draw, text: str, bold: bool, size: int, max_w: int):
    """Largest font (down to 60% of `size`) that fits; long text is cut with an ellipsis."""
    for s in range(size, int(size * 0.6), -2):
        f = _font(bold, s)
        if draw.textlength(text, font=f) <= max_w:
            return text, f
    f = _font(bold, int(size * 0.6))
    while text and draw.textlength(text + "…", font=f) > max_w:
        text = text[:-1]
    return text + "…", f


def _frame(eyebrow: str):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, H], fill=RED)
    d.text((70, 58), eyebrow.upper(), font=_font(True, 30), fill=RED)
    d.rectangle([70, H - 92, W - 70, H - 90], fill=GREY)
    d.text((70, H - 72), "MMA PREDICTOR · mmapredictor.net", font=_font(True, 26), fill=FG)
    note = "Just a prediction - not betting advice"
    f = _font(False, 24)
    d.text((W - 70 - d.textlength(note, font=f), H - 70), note, font=f, fill=MUTED)
    return img, d


def _bar(d, y: int, a: str, b: str, pa: float) -> None:
    x0, x1 = 70, W - 70
    split = x0 + int((x1 - x0) * pa)
    d.rectangle([x0, y, split, y + 26], fill=RED if pa >= 0.5 else GREY)
    d.rectangle([split, y, x1, y + 26], fill=RED if pa < 0.5 else GREY)
    f = _font(True, 30)
    d.text((x0, y + 40), f"{a}  {100 * pa:.0f}%", font=f, fill=FG)
    rt = f"{100 * (1 - pa):.0f}%  {b}"
    d.text((x1 - d.textlength(rt, font=f), y + 40), rt, font=f, fill=FG)


def fight_card(path: Path, eyebrow: str, b: dict) -> None:
    a, c = b["fighter1"]["name"], b["fighter2"]["name"]
    pk = b["pick"]
    img, d = _frame(eyebrow)
    t, f = _fit(d, f"{a} vs. {c}", True, 64, W - 140)
    d.text((70, 120), t, font=f, fill=FG)
    rnd = (pk.get("round") or {}).get("round")
    call = f"PICK: {pk['winner']} by {pk['method']}" + (f", round {rnd}" if rnd and pk["method"] != "Decision" else "")
    t, f = _fit(d, call, True, 40, W - 140)
    d.text((70, 215), t, font=f, fill=FG)
    d.text((70, 275), f"Decision {100 * b.get('p_decision', 0):.0f}% · KO/TKO {100 * b.get('p_ko', 0):.0f}% · "
                      f"Submission {100 * b.get('p_sub', 0):.0f}%", font=_font(False, 30), fill=MUTED)
    _bar(d, 360, a.split()[-1], c.split()[-1], float(b.get("p_fighter1_wins", 0.5)))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG", optimize=True)


def event_card(path: Path, eyebrow: str, title: str, main: dict | None, matchups: list[dict]) -> None:
    img, d = _frame(eyebrow)
    t, f = _fit(d, title, True, 72, W - 140)
    d.text((70, 115), t, font=f, fill=FG)
    if main:
        a, c = main["fighter1"]["name"], main["fighter2"]["name"]
        t, f = _fit(d, f"{a} vs. {c}", True, 44, W - 140)
        d.text((70, 215), t, font=f, fill=FG)
        pk = main["pick"]
        t, f = _fit(d, f"Main event pick: {pk['winner']} by {pk['method']}", False, 34, W - 140)
        d.text((70, 280), t, font=f, fill=MUTED)
        _bar(d, 360, a.split()[-1], c.split()[-1], float(main.get("p_fighter1_wins", 0.5)))
    else:
        d.text((70, 215), "Who will headline? The model's top picks:", font=_font(False, 34), fill=MUTED)
        for i, m in enumerate(matchups[:3]):
            t, f = _fit(d, f"{i + 1}. {m['fighter1']['name']} vs. {m['fighter2']['name']}  {100 * m['probability']:.1f}%",
                        True, 38, W - 140)
            d.text((70, 280 + 62 * i), t, font=f, fill=FG)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG", optimize=True)


def available() -> bool:
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def make(out: Path, kind: str, slug: str, **kw: Any) -> str | None:
    """Writes og/<kind>/<slug>.png under the site; returns its URL path, or None when it could not be made."""
    if not available():
        return None
    rel = f"og/{kind}/{slug}.png"
    try:
        if "bout" in kw:   # fight and dream-fight pages
            fight_card(out / rel, kw["eyebrow"], kw["bout"])
        else:
            event_card(out / rel, kw["eyebrow"], kw["title"], kw.get("main"), kw.get("matchups") or [])
    except Exception as exc:   # an image is never worth failing the export for
        log.info("preview image %s failed: %s", rel, exc)
        return None
    return "/" + rel
