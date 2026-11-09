/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "1" in `npm run dev:mocks`: answer /api/* from src/mocks (development only). */
  readonly VITE_USE_MOCKS?: string;
  /** Backend URL for the dev-server proxy (default http://127.0.0.1:8000). */
  readonly VITE_API_PROXY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
