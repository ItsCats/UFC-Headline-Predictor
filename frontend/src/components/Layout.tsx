/**
 * App shell: black left sidebar navigation (drawer on small screens), black top bar on mobile, theme toggle,
 * backend health (live mode) or snapshot info (static mode), mode strips and the site footer.
 */
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { ROUTE_META, setPageMeta } from "../lib/pageMeta";
import { api, getManifest, isStaticMode } from "../api/client";
import { useApi } from "../api/hooks";
import { dateTime, relative } from "../lib/format";
import { useTheme } from "../lib/theme";
import { IconCalendar, IconCheck, IconNext, IconRank, IconChart, IconCrown, IconDashboard, IconDatabase, IconGauge, IconMenu, IconMoon, IconSun, IconSwords, IconTarget, IconUsers } from "./Icons";

const NAV = [
  { to: "/", label: "Dashboard", icon: IconDashboard, end: true },
  { to: "/predictions", label: "UFC Predictions", icon: IconTarget },
  { to: "/ufc-schedule", label: "Schedule", icon: IconCalendar },
  { to: "/ufc-results", label: "Results", icon: IconCheck },
  { to: "/next-fight", label: "Next Fights", icon: IconNext },
  { to: "/simulator", label: "Fight Simulator", icon: IconSwords },
  { to: "/champions", label: "Future Champions", icon: IconCrown },
  { to: "/fighters", label: "Fighters", icon: IconUsers },
  { to: "/rankings", label: "Rankings", icon: IconRank },
  { to: "/insights", label: "Insights", icon: IconChart },
  { to: "/model", label: "Model Performance", icon: IconGauge },
  { to: "/sources", label: "Data Sources", icon: IconDatabase },
];

function Brand() {
  return (
    <NavLink to="/" className="brand" aria-label="MMA Predictor home">
      <span className="brand-mark" aria-hidden="true">MP</span>
      <span className="brand-text">
        <strong>MMA Predictor</strong>
        <span>Fight forecasts</span>
      </span>
    </NavLink>
  );
}

function ThemeToggle() {
  const { theme, toggle } = useTheme();
  return (
    <button type="button" className="btn btn-ghost btn-sm" onClick={toggle} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
      {theme === "dark" ? <IconSun size={15} /> : <IconMoon size={15} />}
      {theme === "dark" ? "Light theme" : "Dark theme"}
    </button>
  );
}

/** EN / ES / PT: the Spanish and Portuguese versions are static pages for events and fights (seo_i18n.py). */
function LanguageSwitch() {
  const loc = useLocation();
  const ev = /^\/predictions\/([^/]+)$/.exec(loc.pathname);
  const fight = /^\/fights\/([^/]+)$/.exec(loc.pathname);
  const es = ev ? `/es/predicciones/${ev[1]}` : fight ? `/es/peleas/${fight[1]}` : "/es/predicciones";
  const pt = ev ? `/pt/palpites/${ev[1]}` : fight ? `/pt/lutas/${fight[1]}` : "/pt/palpites";
  return (
    <div className="lang-switch" role="group" aria-label="Language">
      <span className="active" aria-current="true">EN</span>
      <a href={es} hrefLang="es" lang="es" title="Español">ES</a>
      <a href={pt} hrefLang="pt" lang="pt" title="Português">PT</a>
    </div>
  );
}

function SnapshotStatus() {
  const m = getManifest();
  return (
    <span className="stack" style={{ gap: 2 }}>
      <span className="row" style={{ gap: 6, color: "#fff", fontWeight: 700 }}>
        <span className="dot" style={{ color: "var(--accent)" }} /> Online snapshot
      </span>
      <span title={m ? dateTime(m.generated_at) : undefined}>Updated {m ? relative(m.generated_at) : "—"}</span>
    </span>
  );
}

function BackendStatus() {
  const health = useApi((s) => api.health(s), []);
  if (health.loading && !health.data) return <span className="muted">Checking backend…</span>;
  if (health.error) {
    return (
      <span className="row" style={{ gap: 6 }} title={health.error.message}>
        <span className="dot" style={{ color: "var(--critical)" }} /> Backend unreachable
      </span>
    );
  }
  const h = health.data!;
  return (
    <span className="stack" style={{ gap: 2 }}>
      <span className="row" style={{ gap: 6 }}>
        <span className="dot" style={{ color: "#2fbf2f" }} /> <span style={{ color: "#fff", fontWeight: 700 }}>Backend v{h.version}</span>
        {h.debug && <span className="badge badge-warning">debug</span>}
      </span>
      <span>{h.model_trained ? "Model trained" : "Model not trained yet"}</span>
    </span>
  );
}

// built at runtime so plain-HTML email scrapers do not find it in the page source
const CONTACT_EMAIL = ["jackanderson0616", "gmail.com"].join("@");

export function Layout({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useEffect(() => setOpen(false), [loc.pathname]);
  useEffect(() => {   // fixed pages; fighter profiles and event predictions set their own title once loaded
    const m = ROUTE_META[loc.pathname];
    if (m) setPageMeta(m.title, m.description);
  }, [loc.pathname]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const staticMode = isStaticMode();
  const manifest = getManifest();
  return (
    <div className="app">
      <a href="#main" className="sr-only">Skip to content</a>
      <aside className={`sidebar${open ? " open" : ""}`} aria-label="Main navigation">
        <Brand />
        <nav className="stack" style={{ gap: 0 }}>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
              <n.icon /> {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          {staticMode ? <SnapshotStatus /> : <BackendStatus />}
          {staticMode && <LanguageSwitch />}
          <ThemeToggle />
        </div>
      </aside>
      <div className={`backdrop${open ? " open" : ""}`} onClick={() => setOpen(false)} aria-hidden="true" />
      <div className="content">
        <div className="topbar">
          <button type="button" className="btn btn-ghost icon-btn" aria-label="Open navigation" aria-expanded={open} onClick={() => setOpen(true)}>
            <IconMenu />
          </button>
          <Brand />
        </div>
        {staticMode && manifest && (
          <div className="mode-bar" role="status">
            <span className="dot" aria-hidden="true" />
            <span>Online snapshot - updated {dateTime(manifest.generated_at)}</span>
            <span className="mode-sub">Predictions, picks and stats update automatically every day.</span>
          </div>
        )}
        {import.meta.env.DEV && import.meta.env.VITE_USE_MOCKS === "1" && (
          <div className="mode-bar warn" role="status">
            <span>Development mock API</span>
            <span className="mode-sub">Every number on this page is a placeholder from src/mocks - not real data.</span>
          </div>
        )}
        <main id="main" className="main">
          {children}
        </main>
        <footer className="site-footer">
          <span>
            <strong>MMA Predictor</strong> · Independent project - not affiliated with the UFC. Model estimates, not guarantees.
          </span>
          <span>
            Not betting advice. For entertainment and information only.
          </span>
          <span className="footer-links">
            <NavLink to="/about">About</NavLink> · <NavLink to="/privacy">Privacy</NavLink> · <NavLink to="/terms">Terms</NavLink> · Contact:{" "}
            <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>
          </span>
          {staticMode && manifest && <span>Snapshot generated {dateTime(manifest.generated_at)}</span>}
        </footer>
      </div>
    </div>
  );
}
