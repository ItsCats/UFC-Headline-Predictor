# Notices

The source code is proprietary - all rights reserved (see LICENSE). Third-party data and fixtures keep their own terms (below).

**Independent project.** This is an unofficial fan/analytics project. It is not affiliated with, endorsed by or
sponsored by the Ultimate Fighting Championship (UFC), Zuffa LLC, TKO Group, ESPN, Paramount, Meta, Sherdog,
Tapology, UFCStats or the Wikimedia Foundation. "UFC" and related names are trademarks of their respective owners
and are used here only to describe the events the model analyses. Predictions are statistical estimates, not
inside information or betting advice.

## Data sources (fetched at runtime, never redistributed in bulk)

| Source | Use | Terms |
|---|---|---|
| UFCStats data via the open-source [scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats) project | historical results and statistics | see that project |
| ESPN public JSON endpoints | schedules, fight cards, nationality | ESPN terms of use |
| Wikipedia / Wikimedia REST API | rankings history, event lists, pageviews | text under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| UFC.com rankings, Octagon API, Sherdog | current rankings / nationality fallback | respective sites' terms; robots.txt respected |
| [nlbair/ufc-data](https://github.com/nlbair/ufc-data) by Noah Bair (collected from BestFightOdds) | closing lines since 2013, stored as probabilities without the margin (hidden model input) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MMA News and Sherdog article sitemaps | addresses and dates of articles only: which fighters booking headlines name together | respective sites' terms; robots.txt respected |
| World Bank open data API | country populations (fighters per million) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Nevada Athletic Commission results PDFs (boxing.nv.gov) | weigh-in weights and referees of UFC cards in Nevada (hidden test input) | public records; robots.txt respected |

`ufcpredictor/seed/geo_places.json.gz` (coordinates and time zones of training bases and venues, a hidden test input)
is derived from [GeoNames](https://www.geonames.org) (via the geonamescache package), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`ufcpredictor/seed/rankings_2013_2017.csv.gz` (official UFC rankings before our own first snapshot) is cut from the Kaggle
dataset [martj42/ufc-rankings](https://www.kaggle.com/datasets/martj42/ufc-rankings), CC0.

The application respects robots.txt, rate limits and `Retry-After`, identifies itself with a descriptive
User-Agent and never bypasses anti-bot protections.

## Test fixtures

`tests/fixtures/` contains small samples of responses captured from the sources above (November 2026) so the
parsers can be tested offline. Wikipedia-derived fixtures are © Wikipedia contributors, licensed CC BY-SA 4.0
(<https://en.wikipedia.org/wiki/UFC_rankings>, <https://en.wikipedia.org/wiki/List_of_UFC_events> and the
event articles named in the file names); other fixtures remain the property of their publishers and are included
solely for interoperability testing.
