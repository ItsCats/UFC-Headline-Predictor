#!/usr/bin/env python3
"""Thursday fight-week post for X and Bluesky, built from the live site's data.

Picks the next UFC event in the coming 9 days that has fight picks, writes a short post (main-event pick, the
boldest call where the default picks and the stats-only view disagree, a link to the event page - the link preview
shows its pick card) and publishes it to each platform whose credentials are set. Without credentials, or with
--dry-run, it only prints the post. Standard library only.

Credentials (GitHub repository secrets, never in code):
  X:        X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET   (OAuth 1.0a user context, read+write app)
  Bluesky:  BLUESKY_HANDLE, BLUESKY_APP_PASSWORD                      (an app password, not the account password)

No odds, no betting language: who the model picks and a link, plus "not betting advice".
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

SITE = os.environ.get("SITE_URL", "https://mmapredictor.net").rstrip("/")
UA = {"User-Agent": "mmapredictor-weekly-post/1.0"}


def get_json(path: str):
    req = urllib.request.Request(f"{SITE}{path}", headers={**UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")[:120] or "x"


def surname(n: str) -> str:
    return n.split()[-1] if n else n


# --------------------------------------------------------------------------- composing
def next_event(today: date, days: int = 9) -> dict | None:
    events = get_json("/data/pages/events.json").get("upcoming") or []
    for ev in events:
        if ev.get("hypothetical") or not ev.get("date"):
            continue
        d = date.fromisoformat(ev["date"])
        if today <= d <= today + timedelta(days=days):
            try:
                picks = get_json(f"/data/picks/{safe_name(ev['key'])}.json")
            except Exception:
                continue
            if picks.get("available") and picks.get("bouts"):
                return {**ev, "picks": picks}
    return None


def compose(ev: dict) -> tuple[str, str, str]:
    """(text, link, title) - text excludes the link; X counts any link as 23 characters."""
    bouts = ev["picks"]["bouts"]
    main = next((b for b in bouts if b.get("is_main_event")), bouts[0])
    pk = main["pick"]
    loser = main["fighter2"]["name"] if pk["winner"] == main["fighter1"]["name"] else main["fighter1"]["name"]
    how = {"KO/TKO": "by KO/TKO", "Submission": "by submission", "Decision": "by decision"}.get(pk.get("method"), "")
    rnd = (pk.get("round") or {}).get("round") if pk.get("method") in ("KO/TKO", "Submission") else None
    when = date.fromisoformat(ev["date"]).strftime("%A")
    lines = [f"{ev['name']}: {when}'s picks are up.",
             f"Main event: {surname(pk['winner'])} over {surname(loser)} ({round(100 * pk['p_win'])}%), likely {how}"
             + (f" in R{rnd}." if rnd else ".")]
    # boldest call: the default pick and the stats-only view disagree, or the closest fight
    split = [b for b in bouts if b.get("stats_only") and b["stats_only"]["pick"]["winner"] != b["pick"]["winner"]]
    if split:
        b = split[0]
        lines.append(f"Split call: with the betting line, {surname(b['pick']['winner'])}; "
                     f"stats only, {surname(b['stats_only']['pick']['winner'])}.")
    else:
        close = min((b for b in bouts if b is not main), key=lambda b: abs(b["pick"]["p_win"] - 0.5), default=None)
        if close:
            lines.append(f"Coin flip: {surname(close['fighter1']['name'])} vs. {surname(close['fighter2']['name'])} "
                         f"({round(100 * close['pick']['p_win'])}% {surname(close['pick']['winner'])}).")
    lines.append(f"All {len(bouts)} fights + You vs the Model. Not betting advice.")
    return "\n".join(lines), f"{SITE}/predictions/{ev['slug']}", ev["name"]


def fit_x(text: str, link: str) -> str:
    """Trim to X's 280 characters (a link counts as 23 plus the newline)."""
    budget = 280 - 24
    while len(text) > budget:
        parts = text.split("\n")
        if len(parts) > 3:   # drop the optional third line first
            parts.pop(2)
            text = "\n".join(parts)
        else:
            text = text[:budget - 1] + "…"
    return f"{text}\n{link}"


def fit_bluesky(text: str) -> str:
    return text if len(text) <= 300 else text[:299] + "…"


# --------------------------------------------------------------------------- X (OAuth 1.0a)
def _pct(s: str) -> str:
    return urllib.parse.quote(s, safe="~-._")


def post_x(status: str) -> str:
    url = "https://api.x.com/2/tweets"
    ck, cs = os.environ["X_API_KEY"], os.environ["X_API_SECRET"]
    tk, ts = os.environ["X_ACCESS_TOKEN"], os.environ["X_ACCESS_SECRET"]
    oauth = {"oauth_consumer_key": ck, "oauth_nonce": secrets.token_hex(16), "oauth_signature_method": "HMAC-SHA1",
             "oauth_timestamp": str(int(time.time())), "oauth_token": tk, "oauth_version": "1.0"}
    base = "&".join(["POST", _pct(url), _pct("&".join(f"{_pct(k)}={_pct(v)}" for k, v in sorted(oauth.items())))])
    key = f"{_pct(cs)}&{_pct(ts)}".encode()
    oauth["oauth_signature"] = base64.b64encode(hmac.new(key, base.encode(), hashlib.sha1).digest()).decode()
    header = "OAuth " + ", ".join(f'{_pct(k)}="{_pct(v)}"' for k, v in sorted(oauth.items()))
    req = urllib.request.Request(url, data=json.dumps({"text": status}).encode(), method="POST",
                                 headers={**UA, "Authorization": header, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read().decode())
    return f"https://x.com/i/web/status/{out['data']['id']}"


# --------------------------------------------------------------------------- Bluesky (AT Protocol)
def _bsky(path: str, body: bytes | dict, token: str | None = None, ctype: str = "application/json") -> dict:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    h = {**UA, "Content-Type": ctype}
    if token:
        h["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"https://bsky.social/xrpc/{path}", data=data, method="POST", headers=h)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def post_bluesky(text: str, link: str, title: str, slug: str) -> str:
    sess = _bsky("com.atproto.server.createSession",
                 {"identifier": os.environ["BLUESKY_HANDLE"], "password": os.environ["BLUESKY_APP_PASSWORD"]})
    tok, did = sess["accessJwt"], sess["did"]
    embed = {"$type": "app.bsky.embed.external",
             "external": {"uri": link, "title": f"{title} predictions & picks", "description": "Winner, method and round "
                          "for every fight - just predictions, not betting advice."}}
    try:   # the event's pick-card image as the link card's thumbnail
        with urllib.request.urlopen(urllib.request.Request(f"{SITE}/og/predictions/{slug}.png", headers=UA), timeout=30) as r:
            blob = _bsky("com.atproto.repo.uploadBlob", r.read(), tok, "image/png")["blob"]
        embed["external"]["thumb"] = blob
    except Exception:
        pass
    rec = {"$type": "app.bsky.feed.post", "text": text, "createdAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
           "embed": embed, "langs": ["en"]}
    out = _bsky("com.atproto.repo.createRecord", {"repo": did, "collection": "app.bsky.feed.post", "record": rec}, tok)
    return f"https://bsky.app/profile/{os.environ['BLUESKY_HANDLE']}/post/{out['uri'].rsplit('/', 1)[-1]}"


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the post, publish nothing")
    ap.add_argument("--today", help="pretend today is YYYY-MM-DD (testing)")
    a = ap.parse_args()
    today = date.fromisoformat(a.today) if a.today else datetime.now(timezone.utc).date()
    ev = next_event(today)
    if not ev:
        print("No UFC event with fight picks in the next 9 days - nothing to post.")
        return 0
    text, link, title = compose(ev)
    x_text, bsky_text = fit_x(text, link), fit_bluesky(text)
    print("---- X ----\n" + x_text + "\n---- Bluesky ----\n" + bsky_text + f"\n[link card: {link}]")
    if a.dry_run:
        return 0
    failed = False
    if all(os.environ.get(k) for k in ("X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_SECRET")):
        try:
            print("X: posted", post_x(x_text))
        except Exception as exc:
            failed = True
            print(f"X: failed - {exc}", file=sys.stderr)
    else:
        print("X: no credentials set - skipped")
    if os.environ.get("BLUESKY_HANDLE") and os.environ.get("BLUESKY_APP_PASSWORD"):
        try:
            print("Bluesky: posted", post_bluesky(bsky_text, link, title, ev["slug"]))
        except Exception as exc:
            failed = True
            print(f"Bluesky: failed - {exc}", file=sys.stderr)
    else:
        print("Bluesky: no credentials set - skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
