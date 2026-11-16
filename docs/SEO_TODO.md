# SEO: what's done and what only you can do

Full research report: [SEO_RESEARCH.md](SEO_RESEARCH.md).

## Already built into the site

| Change | Why it matters |
|---|---|
| A page for every event: `/predictions/ufc-335`, `/predictions/ufc-fight-night-2027-01-16`, ... | Before this, every event link pointed Google at the same generic `/predict` page, so no event could rank on its own. |
| One URL per event, for its whole life | "Who will headline?" before the card is announced, then picks for every fight, then a "predictions vs results" scorecard after the event. |
| A page for every announced fight: `/fights/charles-oliveira-vs-diego-lopes-ufc-335` | Win %, method, round, the reasons behind the pick, and an FAQ. Big sites only write pages for main events. |
| Page text written into the HTML itself | Search engines and AI crawlers (ChatGPT, Perplexity) read the headings, tables and links even without running JavaScript. |
| Search-shaped page titles | For example "UFC 335 Predictions & Picks: Oliveira vs. Lopes + Every Fight", "UFC 338 Predictions: Who Will Headline UFC 338?" and "Diego Lopes: UFC Record, Stats & Next Fight". |
| Fighter pages | A plain-English summary and a "Next fight" link to the fight's prediction. |
| Index cleanup | Long-retired fighters with very few fights are kept out of Google's index. |
| Honest sitemap dates | A page's date only changes when its content does. |
| Real 404s | Unknown URLs no longer look like real pages. |
| Old links still work | `/predict?event=...` links move to the new event pages. |
| Bing / ChatGPT search | Bing (which also powers ChatGPT search and DuckDuckGo) is told about changed pages after every deploy, through IndexNow. |
| Link previews | Each event and fight page gets its own pick-card image when it's shared on X, Discord, iMessage and similar. |
| Other additions | An About page, an RSS feed at `/feed.xml`, and site name and logo markup for Google. |
| Readable fighter URLs | `/fighters/diego-lopes` instead of `/fighters/f166e93d04a8c274`. Old links redirect permanently. |
| Dream fights | 20 curated "who would win?" pages, such as `/dream-fights/conor-mcgregor-2016-vs-max-holloway-2025`, plus a hub at `/dream-fights`. They target searches that today return old articles. |
| Faster pages | Each page now downloads only its own code: about 235 KB on first load instead of about 970 KB. |

## Your to-do list

**Today (10 minutes):**
1. **Google Search Console:**
   - Sitemaps: re-submit `https://mmapredictor.net/sitemap.xml`.
   - URL Inspection: run it on each of these and click **Request indexing**:
     - `https://mmapredictor.net/`
     - `https://mmapredictor.net/predictions/ufc-335`
     - `https://mmapredictor.net/predictions/ufc-336`
     - `https://mmapredictor.net/predictions/ufc-337`
   - This also refreshes the favicon in Google results.
2. **Bing Webmaster Tools** (free, bing.com/webmasters):
   - Sign in and choose **Import from Google Search Console**. It copies the site over in one click.
   - Bing feeds ChatGPT search, Copilot and DuckDuckGo.
   - Its "AI Performance" report shows when AI answers cite the site.

**This week:**

3. **Reddit (the biggest free source of visitors):**
   - Comment in the r/MMA and r/ufc fight-week threads for 2–3 weeks before you post your own link. Subreddits remove brand-new accounts that only self-promote.
   - When you do share, share data people can argue about. Say you made the site.
   - Read each subreddit's rules first.
4. **One r/dataisbeautiful post.**
   - Use a chart from the Insights page, for example finishes by round or knockouts by host city.
   - Tag it [OC] and name the data source and the tool in a comment.

**When the new pages are live (now):**

5. **Show HN** (news.ycombinator.com/showhn.html). Suggested title: "Show HN: A UFC fight simulator – any two fighters, as they were in any year". In your first comment, explain how it works and admit what it gets wrong.
6. **Free X / Bluesky / Threads accounts.** Per event:
   - Post the headliner forecast when the card is booked.
   - Post the full-card picks on fight week (Wednesday). Each fight link shows its own pick card.
   - Post an honest recap on Sunday.
   - Never use sportsbook links, promo codes or "lock of the week" language. Platforms restrict gambling promotion.

**Ongoing:**

7. **Monthly:**
   - In Search Console's **Performance** report, look for pages with many impressions but few clicks.
   - Tell me which ones, and I'll rewrite their titles.
8. **Data stories.** Once a month, pitch a single interesting stat to MMA bloggers, newsletters or small podcasts, for example "underdogs won X% of 2026 main events".

## Rules that keep the site safe

- Don't buy links, swap links or use link networks. Google penalizes them.
- Don't add your own site to Wikipedia. Their conflict-of-interest rules forbid it.
- Use "UFC" only to describe events. Don't use UFC logos, broadcast stills or fighter photos you don't have rights to.

## What to expect

- **First weeks:** fight pages and "who will headline" pages can start getting traffic within weeks.
- **Big queries:** "UFC 335 predictions" is dominated by betting sites and big media, and usually takes months.
- **Peaks:** traffic will spike in fight week and around announcements.
- **What actually counts:** the graded track record, which builds with every event.
