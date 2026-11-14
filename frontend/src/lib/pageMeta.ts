/** Per-page browser-tab title and search description (Google reads both when it renders the page). */
import { useEffect } from "react";

const SITE = "MMA Predictor";
const DEFAULT_DESC =
  "MMA Predictor - data-driven forecasts of who will headline upcoming UFC events, fight-by-fight picks and future champions. Independent project, not affiliated with the UFC.";

export const ROUTE_META: Record<string, { title: string; description: string }> = {
  "/": { title: `${SITE} - UFC headliner forecasts & fight picks`, description: DEFAULT_DESC },
  "/predict": { title: `UFC event predictor - main event & fight picks | ${SITE}`,
    description: "Who will headline the next UFC events, plus winner, method and round picks for every announced fight." },
  "/simulator": { title: `UFC Fight Simulator - any two fighters, any year | ${SITE}`,
    description: "Simulate a fight between any two UFC fighters as they were in any year - at any venue, over 3 or 5 rounds: who wins, how, and in which round." },
  "/privacy": { title: `Privacy Policy | ${SITE}`, description: "What MMA Predictor collects (very little), how it is used and your rights." },
  "/terms": { title: `Terms of Service | ${SITE}`, description: "Terms of use for MMA Predictor: predictions for information and entertainment only, not betting advice; no affiliation with the UFC." },
  "/champions": { title: `Future UFC champions - title chances by year | ${SITE}`,
    description: "Each UFC fighter's chance of winning a title in the next 1 to 10 years, division by division." },
  "/fighters": { title: `UFC fighter stats, records & Elo ratings | ${SITE}`,
    description: "Search every UFC fighter - active, retired or released - with record, Elo rating and career striking and grappling stats." },
  "/insights": { title: `UFC stats & insights - make your own charts | ${SITE}`,
    description: "UFC history in numbers: countries, divisions, knockouts by city, rounds, judging, withdrawals - and a chart builder for any stat." },
  "/model": { title: `Model accuracy & live track record | ${SITE}`,
    description: "How accurate MMA Predictor's headliner and fight-pick models are, tested on past events and tracked live." },
  "/sources": { title: `Data sources | ${SITE}`, description: "Where MMA Predictor's UFC data comes from and how fresh it is." },
};

const SITE_URL = "https://mmapredictor.net";

function setMetaTag(attr: "name" | "property", key: string, value: string) {
  let el = document.querySelector<HTMLMetaElement>(`meta[${attr}="${key}"]`);
  if (!el) {
    el = document.createElement("meta");
    el.setAttribute(attr, key);
    document.head.appendChild(el);
  }
  el.content = value;
}

/** Page-specific structured data (schema.org JSON-LD) for search engines; pass null to remove it. */
export function setJsonLd(data: object | null) {
  const id = "page-jsonld";
  document.getElementById(id)?.remove();
  if (!data) return;
  const el = document.createElement("script");
  el.type = "application/ld+json";
  el.id = id;
  el.textContent = JSON.stringify({ "@context": "https://schema.org", ...data });
  document.head.appendChild(el);
}

export function setPageMeta(title: string, description = DEFAULT_DESC) {
  document.title = title;
  setMetaTag("property", "og:title", title);
  setMetaTag("property", "og:description", description);
  setMetaTag("name", "twitter:title", title);
  setMetaTag("name", "twitter:description", description);
  const url = SITE_URL + window.location.pathname + window.location.search;
  setMetaTag("property", "og:url", url);
  let canon = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
  if (!canon) {
    canon = document.createElement("link");
    canon.rel = "canonical";
    document.head.appendChild(canon);
  }
  canon.href = url;
  let el = document.querySelector<HTMLMetaElement>('meta[name="description"]');
  if (!el) {
    el = document.createElement("meta");
    el.name = "description";
    document.head.appendChild(el);
  }
  el.content = description;
}

/** Sets the page title once `title` is known (pass null while loading). */
export function usePageMeta(title: string | null, description?: string) {
  useEffect(() => {
    if (title) setPageMeta(`${title} | ${SITE}`, description);
  }, [title, description]);
}
