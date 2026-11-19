"""Command-line interface: ``python -m ufcpredictor <command>``.

Commands: init, update, backtest, train, refresh, predict, picks, forecast, matchcast, bonuscast, track, export, serve,
status, diagnose, benchmark (internal only).
Add ``--debug`` to any command for DEBUG logging and full tracebacks.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
import webbrowser

from .config import configure, get_settings


def _progress(p: float, msg: str) -> None:
    print(f"[{p * 100:5.1f}%] {msg}", flush=True)


def _print_error(exc: BaseException, debug: bool) -> None:
    from .errors import describe_exception

    info = describe_exception(exc, include_traceback=True)
    print(f"\nERROR in component '{info['component']}' ({info['type']}): {info['message']}", file=sys.stderr)
    if info.get("hint"):
        print(f"Hint: {info['hint']}", file=sys.stderr)
    if debug:
        print("\n" + info.get("traceback", ""), file=sys.stderr)
    else:
        from .logging_setup import log_file_path

        print(f"Run again with --debug for the full traceback (also written to {log_file_path()}).", file=sys.stderr)


def _check_port(host: str, port: int) -> None:
    import socket

    from .errors import UFCPError

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError as exc:
            raise UFCPError(f"Port {port} on {host} is already in use ({exc}).", component="server",
                            hint=f"Another program (or another copy of this app) uses it. Start with --port 8080 "
                                 f"(run.ps1 -Port 8080) or close the other program.") from exc


def _open_browser_when_ready(host: str, port: int, url: str, timeout: float = 30.0) -> None:
    """Open the browser once the server accepts connections (avoids a 'connection refused' first page)."""
    import socket
    import threading
    import time

    def wait_and_open() -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                with socket.create_connection((host, port), timeout=1):
                    break
            except OSError:
                time.sleep(0.3)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=wait_and_open, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ufcpredictor", description="UFC Headliner Prediction Engine")
    ap.add_argument("--debug", action="store_true", help="debug logging + full tracebacks")
    ap.add_argument("--data-dir", help="data directory (default: ./data)")
    ap.add_argument("--offline", action="store_true", help="never touch the network; use cached data only")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the database")
    u = sub.add_parser("update", help="download / refresh all data sources")
    u.add_argument("--full", action="store_true", help="re-process everything even if unchanged")
    u.add_argument("--steps", help="comma-separated subset of steps")
    b = sub.add_parser("backtest", help="chronological out-of-sample evaluation of all models")
    b.add_argument("--quick", action="store_true", help="fewer models, no ablations (faster)")
    b.add_argument("--years", help="comma-separated test years")
    t = sub.add_parser("train", help="train the production model")
    t.add_argument("--quick", action="store_true")
    r = sub.add_parser("refresh", help="update + backtest + train (what 'Full refresh' does in the UI)")
    r.add_argument("--quick", action="store_true")
    p = sub.add_parser("predict", help="predict the main event of an event, e.g. \"UFC 337\"")
    p.add_argument("event")
    p.add_argument("--date")
    p.add_argument("--country")
    p.add_argument("--type", dest="event_type")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--json", action="store_true")
    s = sub.add_parser("serve", help="start the web application")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--no-browser", action="store_true")
    sub.add_parser("forecast", help="future-champion forecast (who wins a UFC title in the next 1-10 years, and when)")
    sub.add_parser("track", help="score announced main events against earlier predictions + predict unannounced events")
    fp = sub.add_parser("picks", help="train the fight-pick model (winner / method / round for every bout) and show picks")
    fp.add_argument("--no-backtest", action="store_true", help="skip the year-by-year evaluation (reuse the last one)")
    mc = sub.add_parser("matchcast", help="train MatchCast (each fighter's most likely next opponent) and show examples")
    mc.add_argument("--no-backtest", action="store_true", help="skip the year-by-year evaluation (reuse the last one)")
    mc.add_argument("--show", nargs="*", default=[], help="fighter names to print predictions for")
    bc = sub.add_parser("bonuscast", help="train BonusCast (Fight / Performance of the Night chances of every bout)")
    bc.add_argument("--no-backtest", action="store_true", help="skip the year-by-year evaluation (reuse the last one)")
    bc.add_argument("--fetch", action="store_true", help="first read the bonus awards from the Wikipedia event articles")
    ex = sub.add_parser("export", help="write a static snapshot of the site (for Netlify) to a folder")
    ex.add_argument("--out", default="site")
    hb = sub.add_parser("benchmark", help="internal: score MatchCast / CrownCast against the hidden benchmark log "
                                          "(writes data/artifacts/internal/, never exported)")
    hb.add_argument("--collect", action="store_true", help="first log the benchmark's current numbers (a few requests)")
    hb.add_argument("--snapshot", action="store_true", help="first log today's CrownCast / MatchCast numbers for them")
    hb.add_argument("--min-lead-days", type=int, default=1, help="ignore pairs logged this close to the resolution")
    sub.add_parser("status", help="data sources + model status")
    d = sub.add_parser("diagnose", help="network / environment / database diagnostics")
    d.add_argument("--no-network", action="store_true")
    args = ap.parse_args(argv)

    configure(debug=args.debug or None, data_dir=args.data_dir, offline=args.offline or None)
    from . import db
    from .logging_setup import setup_logging

    setup_logging()
    try:
        db.init_db()
        if args.cmd == "init":
            print(f"Database ready at {get_settings().db_path}")
        elif args.cmd == "update":
            from .ingest.pipeline import update_all
            from .predict import score_logged_predictions

            res = update_all(_progress, full=args.full, steps=args.steps.split(",") if args.steps else None)
            score_logged_predictions()
            print(json.dumps({k: v for k, v in res["steps"].items()}, indent=1, default=str))
            failed = [k for k, v in res["steps"].items() if not v.get("ok")]
            if failed:
                print(f"\nSome steps failed: {failed}. The app keeps working with the other sources; "
                      "see `python -m ufcpredictor status`.")
        elif args.cmd == "backtest":
            from .backtest import run_backtest

            years = [int(y) for y in args.years.split(",")] if args.years else None
            rep = run_backtest(progress=_progress, quick=args.quick, years=years, ablations=not args.quick)
            _print_backtest(rep)
        elif args.cmd == "train":
            from .training import train_production

            meta = train_production(_progress, quick=args.quick)
            print(f"Trained model {meta['version']} (selected: {meta['selected_model']})")
        elif args.cmd == "refresh":
            from .backtest import run_backtest
            from .ingest.pipeline import update_all
            from .predict import score_logged_predictions
            from .training import train_production

            update_all(_progress)
            score_logged_predictions()       # same as the UI's 'Full refresh' job: score the prediction log
            rep = run_backtest(progress=_progress, quick=args.quick, ablations=not args.quick)
            _print_backtest(rep)
            meta = train_production(_progress, quick=args.quick)
            print(f"Trained model {meta['version']} (selected: {meta['selected_model']})")
            from .tracking import run_tracking

            run_tracking()        # score announced main events + log predictions for unannounced events
            from .champions_forecast import collect_origins, forecast

            collect_origins(_progress)
            forecast(_progress)
        elif args.cmd == "predict":
            from .predict import predict_event

            res = predict_event(args.event, date_override=args.date, country=args.country, event_type=args.event_type,
                                top_n=args.top)
            if args.json:
                print(json.dumps(res, indent=1, default=str))
            else:
                _print_prediction(res)
        elif args.cmd == "serve":
            import uvicorn

            from .api.app import create_app

            _check_port(args.host, args.port)
            url = f"http://{args.host}:{args.port}"
            app = create_app()
            print(f"UFC Headliner Prediction Engine running at {url}  (press Ctrl+C to stop)")
            if not args.no_browser:
                _open_browser_when_ready(args.host, args.port, url)
            uvicorn.run(app, host=args.host, port=args.port, log_level="debug" if args.debug else "info")
        elif args.cmd == "forecast":
            from .champions_forecast import collect_origins, forecast

            collect_origins(_progress)
            res = forecast(_progress)
            for e in res["evaluation"]:
                print(f"historical reliability, {e['horizon_years']:>2}-year forecasts: AUC {e['auc']:.2f}, "
                      f"top-10 hit rate {e['top10_hit_rate']:.0%} (base rate {e['base_rate']:.1%})")
            for f in res["fighters"][:20]:
                print(f"  {f['name']:<26} {str(f['division']):<22} 5y {f['p_within']['5']:6.1%}  10y {f['p_within']['10']:6.1%}"
                      f"  most likely {f['most_likely_year'] or '-'}")
        elif args.cmd == "picks":
            from .fight_picks import train as train_picks, upcoming_picks

            res = train_picks(_progress, with_backtest=not args.no_backtest)
            ev = res.get("evaluation") or {}
            if ev.get("available"):
                print(f"backtest {ev['years'][0]}-{ev['years'][1]} ({ev['n_bouts']} bouts): winner right "
                      f"{ev['winner_accuracy']:.1%} (higher Elo: {ev['elo_winner_accuracy']:.1%}), method right "
                      f"{ev['method_accuracy_given_winner']:.1%} when the winner is right, exact winner+method "
                      f"{ev['exact_outcome_accuracy']:.1%}, round of finishes {ev['round_accuracy_finishes'] or 0:.1%}")
            wl = (res.get("variants") or {}).get("with_line") or {}
            if wl.get("stats") and wl.get("market") and wl["stats"].get("n"):
                fav = wl.get("favourite") or {}
                print(f"bouts with a betting line ({wl['stats']['n']}): winner right stats only "
                      f"{wl['stats']['winner_accuracy']:.1%}, with betting odds {wl['market']['winner_accuracy']:.1%}, "
                      f"favourite {fav.get('winner_accuracy') or 0:.1%}; default: {res.get('default_variant')}")
            for card in upcoming_picks()[:2]:
                print(f"\n{card['event']['name']} ({card['event']['date']})")
                for b in card["bouts"]:
                    pk = b["pick"]
                    rnd = f" R{pk['round']['round']}" if pk["round"] else ""
                    print(f"  {b['fighter1']['name']} vs {b['fighter2']['name']}: {pk['winner']} by {pk['method']}{rnd} "
                          f"({pk['p_win']:.0%} to win)")
        elif args.cmd == "matchcast":
            from . import matchcast

            res = matchcast.train(_progress, with_backtest=not args.no_backtest)
            bt = res.get("backtest") or {}
            if bt.get("comparison"):
                print(f"MatchCast backtest {bt['years'][0]}-{bt['years'][1]} ({bt['comparison'][0]['n']} predictions, "
                      f"{bt.get('horizon_days_median')} days before the bout; selected: {bt['selected_model']})")
                for c in bt["comparison"]:
                    print(f"  {c['model']:<14} top-1 {c['top1']:6.1%}  top-3 {c['top3']:6.1%}  top-5 {c['top5']:6.1%}  "
                          f"log loss {c['log_loss']:.3f}")
            if args.show:
                live = matchcast.live_predictions()
                want = {n.lower() for n in args.show}
                for fid, rec in live["fighters"].items():
                    if rec["fighter"]["name"].lower() not in want:
                        continue
                    print(f"\n{rec['fighter']['name']} ({rec['fighter']['division']}, rank {rec['fighter']['rank']})")
                    if rec["booked"]:
                        print(f"  booked: vs {rec['booked']['opponent']} at {rec['booked']['event']} ({rec['booked']['date']})")
                    for c in rec["candidates"][:5]:
                        print(f"  {c['p']:6.1%}  {c['name']:<24} {c['summary']}")
                    if rec["p_other"] is not None:
                        print(f"  {rec['p_other']:6.1%}  (someone else)")
        elif args.cmd == "bonuscast":
            from . import bonuscast, bonuses

            if args.fetch:
                print(json.dumps(bonuses.build(progress=_progress), default=str))
            res = bonuscast.train(_progress, with_backtest=not args.no_backtest)
            bt = res.get("backtest") or {}
            cov = bonuses.coverage()
            print(f"bonus data: {cov.get('events_with_awards')} events, {cov.get('fotn')} Fight of the Night bouts, "
                  f"{cov.get('potn')} Performance of the Night awards ({cov.get('unmatched_names')} names unmatched)")
            if bt.get("available"):
                print(f"BonusCast backtest {bt['years'][0]}-{bt['years'][1]} ({bt['n_cards']} cards, {bt['n_bouts']} bouts)")
                for a, lab in (("fotn", "Fight of the Night"), ("potn", "Performance of the Night")):
                    print(f"  {lab} (selected: {bt[a]['selected_model']})")
                    for c in bt[a]["comparison"]:
                        print(f"    {c['model']:<14} top-1 {c['top1'] or 0:6.1%}  top-2 precision {c['precision_top2'] or 0:6.1%}  "
                              f"log loss {c['log_loss']:.4f}  Brier {c['brier']:.4f}")
            for ev in bonuscast.live_predictions()["events"][:2]:
                print(f"\n{ev['event']['name']} ({ev['event']['date']})")
                for b in sorted(ev["bouts"], key=lambda b: b["rank_fotn"])[:3]:
                    print(f"  FOTN {b['p_fotn']:5.1%}  {b['fighter1']['name']} vs {b['fighter2']['name']}: {b['fotn_reason']}")
                for b in sorted(ev["bouts"], key=lambda b: b["rank_potn"])[:3]:
                    print(f"  POTN {b['p_potn']:5.1%}  {b['fighter1']['name']} vs {b['fighter2']['name']}: {b['potn_reason']}")
        elif args.cmd == "track":
            from .tracking import live_accuracy, run_tracking

            res = run_tracking()
            print(json.dumps(res, indent=1, default=str))
            acc = live_accuracy()
            print(f"Live track record: {acc['n_scored_events']} scored events, {acc['pending_events']} pending; "
                  f"estimated top-3 accuracy {acc['metrics']['top3']['estimate']:.1%}")
        elif args.cmd == "benchmark":
            from . import market_benchmark as MB

            if args.collect:
                print(json.dumps(MB.collect(_progress), default=str))
            if args.snapshot:
                print(json.dumps({"crowncast": MB.snapshot_crowncast()}, default=str))
                from . import matchcast

                if matchcast.load() is not None:
                    live = matchcast.live_predictions(with_factors=False, keep_all=True)
                    print(json.dumps({"matchcast": MB.snapshot_matchcast(live)}, default=str))
            res = MB.evaluate(min_lead_days=args.min_lead_days)
            for name in ("matchcast", "crowncast"):
                r = res[name]
                if not r.get("n_questions"):
                    print(f"{name}: no resolved questions with both numbers yet")
                    continue
                mk, md = r["mean"]["market"], r["mean"]["model"]
                print(f"{name}: {r['n_questions']} resolved questions ({r['n_events']} events, {r['n_pairs']} daily "
                      f"pairs): Brier model {md['brier']:.4f} vs benchmark {mk['brier']:.4f}, log loss model "
                      f"{md['log_loss']:.4f} vs benchmark {mk['log_loss']:.4f}")
            print(f"coverage: {json.dumps(res['coverage'])}\nwritten to {res.get('path')}")
        elif args.cmd == "export":
            from pathlib import Path

            from .export import export_site

            man = export_site(Path(args.out), progress=_progress)
            print(json.dumps(man, indent=1, default=str))
        elif args.cmd == "status":
            from . import services

            for s_ in services.sources():
                print(f"{s_['source']:<22} {s_['status']:<9} {'STALE ' if s_['stale'] else ''}last ok: {s_['last_success_at'] or 'never'}"
                      f" | as of {s_['data_as_of'] or '-'}\n    {s_['notes'] or ''}" + (f"\n    error: {s_['last_error']}" if s_['last_error'] else ""))
            print(json.dumps(services.model_status(), indent=1, default=str))
            print(json.dumps(db.table_counts(), indent=1))
        elif args.cmd == "diagnose":
            from . import services

            print(json.dumps(services.diagnostics(network=not args.no_network), indent=1, default=str))
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except BaseException as exc:  # noqa: BLE001 - top-level reporter
        from .logging_setup import get_logger

        lg = get_logger("cli")
        lg.error("command %s failed: %s", args.cmd, exc)
        lg.debug("traceback of the failed command", exc_info=True)   # the log file always gets DEBUG records
        _print_error(exc, get_settings().debug)
        return 1


def _pct(x) -> str:
    if x is None:
        return "n/a"
    return "<0.1%" if x < 0.001 else f"{x * 100:.1f}%"


def _print_backtest(rep: dict) -> None:
    print(f"\nBacktest ({rep.get('n_test_events_primary')} test events, horizon {rep.get('primary_horizon')} days before the event)")
    print(f"{'model':<22}{'top-1':>8}{'top-3':>8}{'top-5':>8}{'logloss':>9}{'brier':>8}{'fighter top-5':>15}")
    for c in rep["comparison"]:
        mark = " <- selected" if c["model"] == rep["selected_model"] else (" (baseline)" if c.get("is_baseline") else "")
        print(f"{c['model']:<22}{_pct(c['top1']):>8}{_pct(c['top3']):>8}{_pct(c['top5']):>8}{c['log_loss']:>9.3f}"
              f"{c['brier']:>8.3f}{_pct(c.get('fighter_top5')):>15}{mark}")
    for r in rep.get("candidate_recall", []):
        print(f"candidate recall @ {r['horizon_days']}d: pairs {_pct(r['pair_recall'])}, fighters {_pct(r['fighter_recall'])}")


def _print_prediction(res: dict) -> None:
    ev = res["event"]
    print(f"\n{ev['name']} — {ev['date']}{' (estimated date)' if ev['date_estimated'] else ''}"
          f" — {ev['location'] or ev['country'] or 'location unknown'}")
    print(f"Model: {res['model']['name']} v{res['model']['version']}  |  {res['days_ahead']} days ahead\n")
    if res.get("announced_main_event"):
        a = res["announced_main_event"]
        print(f"ANNOUNCED main event: {a['fighter1']} vs {a['fighter2']} ({a['source']}); model rank: "
              f"{a['model_rank'] or 'outside candidates'}, probability {_pct(a['model_probability'])}\n")
    print("Predicted main events (model estimates, not guarantees):")
    for m in res["matchups"]:
        lo_hi = f"  [models: {_pct(m['probability_range'][0])}-{_pct(m['probability_range'][1])}]" if m.get("probability_range") else ""
        tags = (" [TITLE]" if m["is_title_fight"] else "") + (" [REMATCH]" if m["is_rematch"] else "")
        print(f"{m['rank']:>2}. {m['fighter1']['name']} vs. {m['fighter2']['name']} — {_pct(m['probability'])}{lo_hi}{tags}")
        print(f"    {m['explanation']['summary']}")
        ups = "; ".join(f"{f['label']} ({f['detail']})" for f in m["explanation"]["factors_up"][:3])
        downs = "; ".join(f"{f['label']} ({f['detail']})" for f in m["explanation"]["factors_down"][:3])
        if ups:
            print(f"    + {ups}")
        if downs:
            print(f"    - {downs}")
    print(f"    Other / not listed — {_pct(res['other_probability'])}")
    print("\nMost likely headliners (any opponent):")
    for f in res["fighters"][:10]:
        print(f"  {f['fighter']['name']:<28} {_pct(f['probability'])}")
    for w in res["data_warnings"]:
        print(f"! {w}")
    print(f"\n{res['disclaimer']}")


if __name__ == "__main__":
    sys.exit(main())
