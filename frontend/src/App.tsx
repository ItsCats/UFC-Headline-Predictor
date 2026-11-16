/** Route table. BrowserRouter is used because FastAPI serves index.html for unknown non-/api paths. */
import type { ReactNode } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { ThemeProvider } from "./lib/theme";
import { Dashboard } from "./pages/Dashboard";
import { Predictor } from "./pages/Predictor";
import { About, EventPage, FightPage } from "./pages/EventPages";
import { Simulator } from "./pages/Simulator";
import { PrivacyPolicy, TermsOfService } from "./pages/Legal";
import { FutureChampions } from "./pages/FutureChampions";
import { Fighters } from "./pages/Fighters";
import { FighterProfile } from "./pages/FighterProfile";
import { Insights } from "./pages/Insights";
import { ModelPerformance } from "./pages/ModelPerformance";
import { DataSources } from "./pages/DataSources";
import { NotFound } from "./pages/NotFound";

/** Resets the error boundary whenever the route changes. */
function Guarded({ children }: { children: ReactNode }) {
  const loc = useLocation();
  return <ErrorBoundary resetKey={loc.pathname + loc.search}>{children}</ErrorBoundary>;
}

export function App() {
  return (
    <ThemeProvider>
      <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Layout>
          <Guarded>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/predict" element={<Predictor />} />
            <Route path="/predictions" element={<Predictor />} />
            <Route path="/predictions/:slug" element={<EventPage />} />
            <Route path="/fights/:slug" element={<FightPage />} />
            <Route path="/about" element={<About />} />
            <Route path="/simulator" element={<Simulator />} />
            <Route path="/privacy" element={<PrivacyPolicy />} />
            <Route path="/terms" element={<TermsOfService />} />
            <Route path="/champions" element={<FutureChampions />} />
            <Route path="/fighters" element={<Fighters />} />
            <Route path="/fighters/:id" element={<FighterProfile />} />
            <Route path="/insights" element={<Insights />} />
            <Route path="/model" element={<ModelPerformance />} />
            <Route path="/sources" element={<DataSources />} />
            {/* old path; /data/ is the static snapshot's file directory on static hosts, so the page lives at /sources */}
            <Route path="/data" element={<Navigate to="/sources" replace />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
          </Guarded>
        </Layout>
      </BrowserRouter>
    </ThemeProvider>
  );
}
