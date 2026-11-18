/**
 * Entry point.
 *
 * Development mock mode: `npm run dev:mocks` sets VITE_USE_MOCKS=1 and the placeholder API in src/mocks/ is
 * installed as a fetch shim. The check is guarded by `import.meta.env.DEV`, which Vite replaces with `false` in
 * production builds, so the dynamic import (and every mock file) is dropped from the production bundle.
 */
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initDataMode } from "./api/client";
import "./styles/global.css";

/**
 * The Spanish (/es/...) and Portuguese (/pt/...) event and fight pages are static HTML written by seo_i18n.py:
 * the prerendered page is the page, so the app does not take it over. An unknown /es/ or /pt/ URL (served the bare
 * shell with a 404) has no prerendered page, and the app still starts to show its "not found" page.
 */
function isStaticLocalizedPage(path: string, root: Element | null): boolean {
  return /^\/(es|pt)(\/|$)/.test(path) && root?.querySelector("[data-static]") != null;
}

async function bootstrap(): Promise<void> {
  if (isStaticLocalizedPage(window.location.pathname, document.getElementById("root"))) return;
  if (import.meta.env.DEV && import.meta.env.VITE_USE_MOCKS === "1") {
    const { installMockApi } = await import("./mocks/install");
    installMockApi();
  }
  // Static "online snapshot" (Netlify) vs live API: decided once, before the first render, from /data/manifest.json.
  await initDataMode();
  const el = document.getElementById("root");
  if (!el) throw new Error("UFC Headline Predictor UI: #root element missing from index.html");
  createRoot(el).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void bootstrap();
