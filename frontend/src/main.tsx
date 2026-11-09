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

async function bootstrap(): Promise<void> {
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
