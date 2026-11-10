# MMA Predictor – web UI

React 18 + TypeScript + Vite single-page app. The production build is written to `../ufcpredictor/web/` and is served
by the FastAPI backend (which returns `index.html` for every non-`/api` path, so client-side routes work on reload), or by a
static host such as Netlify after `ufcpredictor/export.py` has copied it next to the exported JSON files.

## Commands

```bash
cd frontend
npm ci                 # install the exact versions from package-lock.json
npm run dev            # dev server on http://localhost:5173, /api proxied to the backend (default http://127.0.0.1:8000)
npm run dev:mocks      # dev server answering /api/* from src/mocks (placeholder data, no backend needed)
npm run typecheck      # tsc --noEmit
npm run build          # type-check + production bundle into ../ufcpredictor/web
```

Use another backend URL for the dev proxy with `VITE_API_PROXY=http://127.0.0.1:8765 npm run dev`
(on Windows PowerShell: `$env:VITE_API_PROXY="http://127.0.0.1:8765"; npm run dev`).

### Static "online snapshot" mode (Netlify)

At startup `src/main.tsx` awaits `initDataMode()` (`src/api/client.ts`), which fetches `/data/manifest.json`. If it is
HTTP 200 JSON with `mode: "static"`, every `api.*` call is answered from the files `export.py` wrote under `/data/`
instead of the live `/api` (mapping in `staticRequest`, mirroring `export.py`; `safeName` mirrors `safe_name`):

| API call | static file |
| --- | --- |
| `/api/dashboard`, `/api/events/upcoming` | `dashboard.json` (missing top picks are filled from the precomputed predictions) |
| `/api/sources`, `/api/data/issues`, `/api/divisions` | `sources.json`, `issues.json` (severity filtered client-side), `divisions.json` |
| `/api/model/performance`, `/api/accuracy`, `/api/predictions/history` | `model_performance.json`, `accuracy.json`, `predictions_history.json` |
| `/api/fighters?q=&division=&limit=` | `fighters/index.json`, filtered client-side (accent-insensitive) |
| `/api/fighters/{id}` | `fighters/{safeName(id)}.json` |
| `/api/insights/{kind}` | `insights/{kind}.json`, leaders: `insights/leaders_{category}.json` (other filters disabled) |
| `POST /api/predict`, `/api/events/resolve` | `predictions/index.json` -> exact key, then name (case/accent-insensitive), then "UFC <number>" |

Jobs, diagnostics, logs and custom predictions are hidden ("Available in the desktop app"). A missing file (404, or
`index.html` served by an SPA rewrite) becomes a clean `ApiError` ("not included in this online snapshot"). The Data
Sources page lives at `/sources` because `/data/` is the snapshot's file directory on static hosts.

### Mock mode

`npm run dev:mocks` loads `.env.mocks` (`VITE_USE_MOCKS=1`). `src/main.tsx` then installs a fetch shim from
`src/mocks/install.ts` - only when `import.meta.env.DEV` is true, so the mocks are dropped from production builds.
All mock content is deliberately labelled placeholder data ("Fighter A", "Placeholder Event 41", "Country A") and a
banner on every page says so. Useful switches:

* predict an event whose name contains `fail` → contract-shaped 422 error with a traceback;
* open `/fighters/mock-missing` → 404 error panel;
* add `?mockfail=1` to any URL → every endpoint fails (backend-down simulation).

The mocks are typed against `src/api/types.ts`, so `npm run typecheck` checks them against the contract.

## Structure

```
src/
  main.tsx                entry; dev-only mock install
  App.tsx                 routes (BrowserRouter) + per-route error boundary
  api/
    types.ts              TS mirror of docs/CONTRACTS.md §7 (and the §6 insights shapes)
    client.ts             typed fetch client (live API or static snapshot); every failure becomes an ApiError
    guards.ts             fills missing list fields with [] so partial responses render empty states instead of crashing
    insights.ts           normalisers for /api/insights/* (tolerate key aliases, fraction vs percent)
    hooks.ts              useApi (abortable fetch state), useDebounced, useInterval
  components/             Layout (sidebar/drawer, theme toggle, backend status), ErrorPanel, ErrorBoundary,
                          States (skeletons, empty, warnings, Async), DataTable (sortable), Badges, ProbBar,
                          Common (Card, StatTile, Tabs, Segmented, DefinitionsBlock, FighterLink), charts, Icons,
                          Accuracy (live track record: dashboard card + Model Performance section)
  lib/                    format (percent / "<0.1%" / dates), theme (light default, persisted), constants
  pages/                  Dashboard, Predictor, Fighters, FighterProfile, Insights (+ insights/* tabs),
                          ModelPerformance, DataSources, NotFound
  mocks/                  development-only placeholder API
```

## Conventions

* Probabilities are shown exactly as the API returns them - the client never re-normalises.
* Percentages use one decimal; probabilities below 0.1% render as `<0.1%`.
* No external requests: no CDN, web fonts or analytics (system font stack, inline SVG icons).
* White ufc.com-inspired theme by default (black navigation, one red accent `#d20a0a`, bold uppercase condensed
  headings from local fonts, sharp corners); the dark theme toggle is stored in `localStorage["ufcp-theme"]`.
* No UFC logos or trademarks: the brand is "MMA Predictor" (mmapredictor.net); the footer states the project is independent.
* Chart colours use a fixed categorical order (`lib/theme.tsx`): red first ("our pick" - the selected model, the
  model's probabilities), then black and grey, then distinct hues; a model / series keeps its colour when filters change.
