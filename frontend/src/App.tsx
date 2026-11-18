/** Route table. BrowserRouter is used because FastAPI serves index.html for unknown non-/api paths. */
import { Suspense, lazy, type ReactNode } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { Layout } from "./components/Layout";
import { SkeletonCard } from "./components/States";
import { ThemeProvider } from "./lib/theme";
import { Dashboard } from "./pages/Dashboard";
import { NotFound } from "./pages/NotFound";

// every page but the dashboard loads on demand, so a visitor downloads only the code of the page they open
const page = <K extends string>(load: () => Promise<Record<K, () => JSX.Element | null>>, name: K) =>
  lazy(() => load().then((m) => ({ default: m[name] })));
const Predictor = page(() => import("./pages/Predictor"), "Predictor");
const EventPage = page(() => import("./pages/EventPages"), "EventPage");
const FightPage = page(() => import("./pages/EventPages"), "FightPage");
const About = page(() => import("./pages/EventPages"), "About");
const SchedulePage = page(() => import("./pages/MorePages"), "SchedulePage");
const ResultsHub = page(() => import("./pages/MorePages"), "ResultsHub");
const CompareHub = page(() => import("./pages/MorePages"), "CompareHub");
const ComparePageView = page(() => import("./pages/MorePages"), "ComparePageView");
const RankingsHub = page(() => import("./pages/MorePages"), "RankingsHub");
const RankingsDivisionPage = page(() => import("./pages/MorePages"), "RankingsDivisionPage");
const NextFightHub = page(() => import("./pages/MorePages"), "NextFightHub");
const NextFightPageView = page(() => import("./pages/MorePages"), "NextFightPageView");
const UpsetsPage = page(() => import("./pages/TrackPages"), "UpsetsPage");
const PredictablePage = page(() => import("./pages/TrackPages"), "PredictablePage");
const AllTimeEloPage = page(() => import("./pages/TrackPages"), "AllTimeEloPage");
const DreamFightPage = page(() => import("./pages/EventPages"), "DreamFightPage");
const DreamFightsHub = page(() => import("./pages/EventPages"), "DreamFightsHub");
const Simulator = page(() => import("./pages/Simulator"), "Simulator");
const PrivacyPolicy = page(() => import("./pages/Legal"), "PrivacyPolicy");
const TermsOfService = page(() => import("./pages/Legal"), "TermsOfService");
const FutureChampions = page(() => import("./pages/FutureChampions"), "FutureChampions");
const Fighters = page(() => import("./pages/Fighters"), "Fighters");
const FighterProfile = page(() => import("./pages/FighterProfile"), "FighterProfile");
const Insights = page(() => import("./pages/Insights"), "Insights");
const ModelPerformance = page(() => import("./pages/ModelPerformance"), "ModelPerformance");
const DataSources = page(() => import("./pages/DataSources"), "DataSources");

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
          <Suspense fallback={<SkeletonCard height={320} />}>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/predict" element={<Predictor />} />
            <Route path="/predictions" element={<Predictor />} />
            <Route path="/predictions/:slug" element={<EventPage />} />
            <Route path="/fights/:slug" element={<FightPage />} />
            <Route path="/about" element={<About />} />
            <Route path="/dream-fights" element={<DreamFightsHub />} />
            <Route path="/upsets" element={<UpsetsPage />} />
            <Route path="/predictable-fighters" element={<PredictablePage />} />
            <Route path="/rankings/all-time-elo" element={<AllTimeEloPage />} />
            <Route path="/rankings" element={<RankingsHub />} />
            <Route path="/rankings/:division" element={<RankingsDivisionPage />} />
            <Route path="/ufc-schedule" element={<SchedulePage />} />
            <Route path="/ufc-results" element={<ResultsHub />} />
            <Route path="/compare" element={<CompareHub />} />
            <Route path="/compare/:slug" element={<ComparePageView />} />
            <Route path="/next-fight" element={<NextFightHub />} />
            <Route path="/next-fight/:slug" element={<NextFightPageView />} />
            <Route path="/dream-fights/:slug" element={<DreamFightPage />} />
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
          </Suspense>
          </Guarded>
        </Layout>
      </BrowserRouter>
    </ThemeProvider>
  );
}
