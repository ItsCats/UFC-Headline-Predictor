/**
 * Theme handling: light (white, ufc.com-style) by default, optional dark theme, persisted in localStorage ("ufcp-theme").
 * Chart colours are exposed as concrete hex values (Recharts needs real colours, not CSS variables).
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

export type Theme = "dark" | "light";
const STORAGE_KEY = "ufcp-theme";

function initialTheme(): Theme {
  try {
    return localStorage.getItem(STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

/**
 * Categorical palette (fixed order, never cycled) + chart chrome per theme. The first series is the accent red and
 * means "our pick" (the selected model, the model's probabilities); black and grey follow, then distinct hues.
 */
const CHART = {
  dark: {
    series: ["#ef3b40", "#d6d5cf", "#3987e5", "#c98500", "#199e70", "#9085e9", "#d95926", "#d55181"],
    good: "#0ca30c",
    critical: "#d03b3b",
    grid: "#2e2e2b",
    axis: "#96958c",
    text: "#c3c2b7",
    surface: "#1a1a19",
    muted: "#4a4a45",
    seq: ["#104281", "#184f95", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef"],
  },
  light: {
    series: ["#d20a0a", "#1f1f1f", "#8f8f8f", "#2a78d6", "#c98500", "#1baf7a", "#7a5cc9", "#e87ba4"],
    good: "#0b8a0b",
    critical: "#d20a0a",
    grid: "#e9e9e9",
    axis: "#6e6e6e",
    text: "#333333",
    surface: "#ffffff",
    muted: "#c8c8c8",
    seq: ["#fde7e7", "#fbcfcf", "#f6a9a9", "#f08080", "#e85757", "#de3131", "#d20a0a", "#ab0808", "#850606"],
  },
} as const;

export type ChartColors = (typeof CHART)[Theme];

interface ThemeCtx {
  theme: Theme;
  toggle: () => void;
  colors: ChartColors;
}

const Ctx = createContext<ThemeCtx>({ theme: "light", toggle: () => undefined, colors: CHART.light });

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>(initialTheme);
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      /* storage unavailable - theme still applies for this session */
    }
  }, [theme]);
  const toggle = useCallback(() => setTheme((t) => (t === "dark" ? "light" : "dark")), []);
  const value = useMemo(() => ({ theme, toggle, colors: CHART[theme] }), [theme, toggle]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export const useTheme = () => useContext(Ctx);
export const useChartColors = () => useContext(Ctx).colors;
