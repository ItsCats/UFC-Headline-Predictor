# UFC Headliner Prediction Engine

Predicts **who will headline upcoming UFC events before the main event is announced**, from public data
only, and explains why. It learns UFC booking patterns from every UFC card since 2005, is evaluated with a
strictly chronological, leakage-safe backtest, and ships as a local web app (FastAPI + React) for Windows 11.

* **Event Predictor** – choose an upcoming event (or type a future one such as `UFC 337`): ranked candidate
  main events with calibrated probabilities, an explicit *other / not listed* probability, per-fighter headliner
  probabilities, and explanations (rank, championship implications, recent results, headlining history,
  availability, factors raising/lowering the probability).
* **Dashboard** – upcoming events, announced vs predicted main events, current champions, data freshness.
* **Future Champions** – who will win a UFC title in the next 1-10 years and in which year: division races,
  Contender Series / TUF prospects, top-ranked contenders, with the forecast's measured reliability. Retired and
  released fighters (no longer on the UFC roster) are left out and listed separately.
* **Fighters** – profiles with Elo history, rank history, performance trends, fight log, title reigns.
* **Insights** – stats explorer: which countries produce the best fighters, which divisions have the most
  KOs/submissions, finish-rate trends by year, all-time leaders, methods by round, biggest upsets - plus deep dives:
  per-fighter stat leaderboards, countries & regions (home advantage, head-to-head, fighters per million), striking,
  grappling, round-by-round fatigue, events & venues (UFC Apex, altitude, layoffs, rematches), physical & age, judging & Elo.
* **Model Performance** – out-of-sample accuracy (top-1/3/5), log loss, Brier score, calibration diagrams,
  comparison of 7+ models and baselines, results by era / event type / horizon, feature importance, ablations.
* **Data Sources** – live status of every source, last successful update, stale/missing data, errors with
  tracebacks, network diagnostics, background jobs, log viewer.

**Measured accuracy (out-of-sample, 540 UFC events 2014-2026, predicting 60 days before each event, ~1,200
candidate pairings per event):** the model's single top pick is the real main event for **13.3%** of events and
the real main event is in its top 5 for **25%** (numbered events: **24%** / **41%**; Fight Nights: 9% / 18%). Much of
this comes from bookings that are already public at prediction time (the rankings list the two fighters as each
other's next fight, or the event article names them): on those events the top 5 holds the main event **60%** of the
time. For events whose main event was **not yet reported or listed anywhere** it is far harder - top-5 about 3-5%
(numbered events 14%) - and that is the honest "predicting it before anyone knows" number the live tracker scores.
A "champion vs. highest-ranked contender" rule of thumb manages 0.3% / 1.5%. Full breakdown: [docs/RESULTS.md](docs/RESULTS.md). The website
also shows a live track record that updates automatically as new main events are announced.

**Future Champions:** a separate 1-10 year forecast of who will win a UFC title and in which year, covering
ranked contenders and new fighters from Dana White's Contender Series and The Ultimate Fighter (see
[docs/METHODOLOGY.md §10](docs/METHODOLOGY.md); measured AUC 0.89 at 1 year, falling to 0.70 at 10 years).

How it works (sources tested, algorithms, leakage controls): **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.
Latest measured accuracy: **[docs/RESULTS.md](docs/RESULTS.md)** (also on the *Model Performance* page).

---

## Install and run on Windows 11 (PowerShell)

**Requirements:** Windows 11, an internet connection, and **Python 3.12** (3.10–3.13 also work) from
<https://www.python.org/downloads/windows/> — during installation tick **"Add python.exe to PATH"**.
Python 3.14 is not supported yet: one dependency (`mwparserfromhell`) has no pre-built Windows wheel for it, so
pip would need the Microsoft C++ Build Tools. Node.js is *not* needed (the web interface is pre-built).

Open **PowerShell** in the project folder (in File Explorer: open the folder, right-click an empty area →
*Open in Terminal*; or type `powershell` in the address bar and press Enter) and run:

```powershell
# 1) one-time setup (installed 3.13/3.11/3.10 instead? use py -3.13 etc.; `py --list` shows what you have)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2) first data download + historical backtest + model training (one command; 30-90 minutes the first time)
python -m ufcpredictor refresh

# 3) start the web app (opens http://127.0.0.1:8000 in your browser)
python -m ufcpredictor serve
```

If `Activate.ps1` is blocked ("running scripts is disabled on this system"), run this once and retry:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

(Or skip activation entirely and call the venv's Python directly, e.g. `.\.venv\Scripts\python.exe -m ufcpredictor serve`.)

**Shortcut:** `run.ps1` does all of the above (creates the venv, installs packages when `requirements.txt`
changed, refreshes data on the first run, starts the server). It works in Windows PowerShell 5.1 and PowerShell 7:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1            # setup if needed + start
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Refresh   # update data + retrain, then start
powershell -ExecutionPolicy Bypass -File .\run.ps1 -DebugMode # verbose logging + full tracebacks
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Port 8080   # use another port if 8000 is taken
```

Next time you only need:

```powershell
.\.venv\Scripts\Activate.ps1
python -m ufcpredictor serve
```

Everything can also be triggered from the browser: **Data Sources → Update data / Backtest / Train / Full refresh**.

### Keeping it up to date

The model improves as new events, rankings and announcements appear. Click **Full refresh** in the app (or run
`python -m ufcpredictor refresh`) once a week or after an event. Data downloads are incremental (unchanged files
are not downloaded again), and every prediction you make is logged and automatically scored once the event happens,
building a genuine out-of-sample track record (*Event Predictor → Prediction history*).

## Host it online (Netlify + GitHub Actions, free)

Netlify serves static files, so the website online is a **snapshot that refreshes itself every day**: a scheduled
GitHub Actions job (`.github/workflows/update-and-deploy.yml`) downloads new data, scores the live accuracy
(predictions vs. newly announced main events), retrains the headliner model daily (the full 13-year backtest runs weekly), predicts every upcoming event (plus the next two
numbered events) and deploys the result to Netlify. GitHub Actions minutes are unlimited for public repositories.

One-time setup (about 10 minutes, no command line needed):

1. **Create the Netlify site.** Sign in at <https://app.netlify.com> → *Add new site* → *Deploy manually* → drag
   any small folder (e.g. the `docs` folder) onto the page. This only creates the site; the pipeline replaces the
   content. Then *Site configuration* → *Change site name* if you want a nicer URL.
2. **Copy the Site ID:** *Site configuration → General → Site details → Site ID*.
3. **Create a token:** click your avatar → *User settings → Applications → Personal access tokens → New access
   token* (give it a name, choose an expiry, copy it).
4. **Add both as GitHub secrets:** GitHub repo → *Settings → Secrets and variables → Actions → New repository
   secret*: `NETLIFY_SITE_ID` = the Site ID, `NETLIFY_AUTH_TOKEN` = the token. Also add `DATA_BACKUP_KEY` = any long
   random password: the daily database backup (a release asset, which anyone can download from a public repository)
   is encrypted with it. Without it no backup is uploaded.
5. **Run it once:** GitHub repo → *Actions* → *Update data, track accuracy, deploy* → *Run workflow* (tick
   *Force a full backtest + retrain* the first time). The first run takes 1–2 hours (full data download,
   13-year backtest, training); later daily runs take 10–30 minutes. After that it runs every day by itself.

The scheduled job only runs from the repository's **default branch**, so make sure this code is on it
(Settings → Branches, or merge the pull request). Without the secrets the job still runs and attaches the built
site as a downloadable artifact. Custom "what-if" predictions (any date/country), the job buttons and
diagnostics are available in the desktop app (`python -m ufcpredictor serve`).

### How the accuracy number on the website updates

Every upcoming event without an announced main event gets a logged prediction each day. When the UFC announces
the main event (detected from ESPN/Wikipedia) or the event happens, every prediction made **before** the
announcement is scored. The site shows the estimated accuracy (top-3 / top-5 matchup, top-5 fighters) as a
Bayesian estimate that starts from the historical backtest and moves up or down with each new result, alongside
the full list of scored events. Predictions made after an announcement are never counted.

## Command-line reference

| Command | What it does |
|---|---|
| `python -m ufcpredictor init` | create the database (automatic in every other command) |
| `python -m ufcpredictor update` | download / refresh all sources (`--full` to re-process everything) |
| `python -m ufcpredictor backtest` | chronological out-of-sample evaluation of every model (`--quick` = fewer models) |
| `python -m ufcpredictor train` | train the production model (uses the backtest's best model) |
| `python -m ufcpredictor refresh` | update + backtest + train |
| `python -m ufcpredictor predict "UFC 337"` | predictions in the terminal (`--date 2027-03-07 --country "United States"` for hypothetical events, `--json`) |
| `python -m ufcpredictor track` | score newly announced main events against earlier predictions + log predictions for unannounced events |
| `python -m ufcpredictor export --out site` | write the static website snapshot (what the Netlify pipeline deploys) |
| `python -m ufcpredictor serve` | web app on <http://127.0.0.1:8000> (`--port`, `--no-browser`) |
| `python -m ufcpredictor status` | data-source and model status |
| `python -m ufcpredictor diagnose` | network checks per source, environment, database counts |

Add `--debug` **before** the command (e.g. `python -m ufcpredictor --debug update`) for debug logging and full
tracebacks. Logs are written to `data\logs\ufcpredictor.log` (always at DEBUG level, rotated at 5 MB, 5 old
files kept). `--offline` uses cached data only; `--data-dir D:\ufc-data` keeps the data somewhere else
(or set `$env:UFCP_DATA_DIR`).

## Debugging / reliability

* Each data source is isolated: if one fails (site down, HTML changed, blocked), the failure is recorded with the
  component name, message, hint and traceback on the *Data Sources* page and the other sources still update.
  Cached copies are used when the network fails and are flagged **stale**.
* Before training, the dataset is validated (event/bout counts, identity resolution, main-event labels, dates,
  duplicates). Training refuses to run on an empty or corrupted dataset and explains exactly what is missing.
* `python -m ufcpredictor diagnose` (or *Data Sources → Diagnostics*) checks DNS, HTTP status, latency and
  anti-bot challenges for every source. For a bug report, attach its output plus the log file:
  `python -m ufcpredictor --debug diagnose > diagnose.txt` (redirected output never crashes on non-ASCII
  fighter names; characters the console cannot show are replaced by `?`).
* The app respects `robots.txt`, rate limits and `Retry-After`, identifies itself with a descriptive User-Agent,
  and never bypasses anti-bot challenges (UFCStats.com and Tapology currently use them, so the app uses other
  sources – see METHODOLOGY.md).

## Tests

```powershell
python -m pytest            # ~300 offline tests (parsers on real captured responses, leakage, models, API)
$env:UFCP_NETWORK_TESTS = "1"; python -m pytest -m network   # optional live checks against the real sources
```

## Project layout

```
ufcpredictor/          Python package
  sources/             one adapter per website/API (pure parsers + polite fetchers)
  ingest/              pipeline, normalisation, entity resolution, validation
  features/            point-in-time fighter history, Elo, champions, rankings, candidates, matchup features
  models/              conditional logit, logistic regression, random forest, LightGBM, XGBoost, calibration, ensemble, metrics
  backtest.py          rolling-origin evaluation + model selection
  training.py          production training      predict.py   live predictions + explanations
  insights.py          stats explorer (+ insights_deep.py deep dives)   api/app.py   FastAPI app      cli.py   command line
  web/                 pre-built React frontend
frontend/              React + TypeScript source (only needed to modify the UI: npm ci && npm run build)
tests/                 pytest suite + real captured responses in tests/fixtures
docs/                  METHODOLOGY.md, RESULTS.md, CONTRACTS.md
data/                  created at runtime: SQLite database, HTTP cache, models, logs (not committed)
```

## Honest limitations

These are model estimates, not guarantees. Fight Night main events in particular depend on private
negotiations, so even a good model spreads probability over many plausible matchups; numbered events (usually
title fights) are far more predictable. See docs/RESULTS.md for measured accuracy and docs/METHODOLOGY.md §8.

## License

Copyright (c) 2026 itscats. All rights reserved - see [LICENSE](LICENSE). Third-party data sources keep their
own terms ([NOTICE.md](NOTICE.md)).
