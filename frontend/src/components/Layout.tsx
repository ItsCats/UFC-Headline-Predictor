/** App shell: left sidebar navigation (drawer on small screens), top bar on mobile, theme toggle, backend health. */
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { api } from "../api/client";
import { useApi } from "../api/hooks";
import { useTheme } from "../lib/theme";
import { IconChart, IconDashboard, IconDatabase, IconGauge, IconMenu, IconMoon, IconSun, IconTarget, IconUsers } from "./Icons";

const NAV = [
  { to: "/", label: "Dashboard", icon: IconDashboard, end: true },
  { to: "/predict", label: "Event Predictor", icon: IconTarget },
  { to: "/fighters", label: "Fighters", icon: IconUsers },
  { to: "/insights", label: "Insights", icon: IconChart },
  { to: "/model", label: "Model Performance", icon: IconGauge },
  { to: "/data", label: "Data Sources", icon: IconDatabase },
];

function Brand() {
  return (
    <NavLink to="/" className="brand" aria-label="UFC Headline Predictor home">
      <span className="brand-mark" aria-hidden="true">ME</span>
      <span className="brand-text">
        <strong>Headline Predictor</strong>
        <span>UFC main-event model</span>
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
        <span className="dot" style={{ color: "var(--good)" }} /> Backend v{h.version}
        {h.debug && <span className="badge badge-warning">debug</span>}
      </span>
      <span>{h.model_trained ? "Model trained" : "Model not trained yet"}</span>
    </span>
  );
}

export function Layout({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  useEffect(() => setOpen(false), [loc.pathname]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="app">
      <a href="#main" className="sr-only">Skip to content</a>
      <aside className={`sidebar${open ? " open" : ""}`} aria-label="Main navigation">
        <Brand />
        <nav className="stack" style={{ gap: 2 }}>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
              <n.icon /> {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <BackendStatus />
          <ThemeToggle />
        </div>
      </aside>
      <div className={`backdrop${open ? " open" : ""}`} onClick={() => setOpen(false)} aria-hidden="true" />
      <div style={{ minWidth: 0 }}>
        <div className="topbar">
          <button type="button" className="btn btn-ghost icon-btn" aria-label="Open navigation" aria-expanded={open} onClick={() => setOpen(true)}>
            <IconMenu />
          </button>
          <Brand />
        </div>
        <main id="main" className="main">
          {import.meta.env.DEV && import.meta.env.VITE_USE_MOCKS === "1" && (
            <div className="alert alert-warning small" role="status" style={{ marginBottom: 16, padding: "8px 12px" }}>
              <div className="alert-body">
                <strong>Development mock API.</strong> Every number on this page is a placeholder from src/mocks - not real data.
              </div>
            </div>
          )}
          {children}
        </main>
      </div>
    </div>
  );
}
