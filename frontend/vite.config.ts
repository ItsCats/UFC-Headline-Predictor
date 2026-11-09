import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import path from "node:path";

/**
 * Vite configuration for the UFC Headline Predictor web UI.
 *
 * - `npm run dev`        : dev server on :5173, /api proxied to the FastAPI backend (VITE_API_PROXY, default http://127.0.0.1:8000)
 * - `npm run dev:mocks`  : dev server that answers /api/* from src/mocks (loads .env.mocks -> VITE_USE_MOCKS=1)
 * - `npm run build`      : type-check + production bundle into ../ufcpredictor/web (served by FastAPI)
 *
 * Mocks are only ever loaded behind `import.meta.env.DEV`, so they are tree-shaken out of production builds.
 */
const here = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, here, "VITE_");
  const apiTarget = env.VITE_API_PROXY || "http://127.0.0.1:8000";
  return {
    base: "/",
    plugins: [react()],
    server: {
      port: 5173,
      strictPort: false,
      proxy: env.VITE_USE_MOCKS === "1" ? undefined : { "/api": { target: apiTarget, changeOrigin: true } },
    },
    build: {
      outDir: path.resolve(here, "../ufcpredictor/web"),
      emptyOutDir: true,
      sourcemap: false,
      chunkSizeWarningLimit: 900,
      rollupOptions: {
        output: {
          manualChunks: {
            react: ["react", "react-dom", "react-router-dom"],
            charts: ["recharts"],
          },
        },
      },
    },
  };
});
