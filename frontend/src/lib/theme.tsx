/**
 * Theme handling: dark by default, optional light theme, persisted in localStorage ("ufcp-theme").
 * Chart colours are exposed as concrete hex values (Recharts needs real colours, not CSS variables).
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

export type Theme = "dark" | "light";
const STORAGE_KEY = "ufcp-theme";

function initialTheme(): Theme {
  try {
    return localStorage.getItem(STORAGE_KEY) === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

/** Validated categorical palette (fixed order, never cycled) + chart chrome per theme. */
const CHART = {
  dark: {
    series: ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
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
    series: ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    good: "#0ca30c",
    critical: "#d03b3b",
    grid: "#e6e5e0",
    axis: "#6b6a65",
    text: "#52514e",
    surface: "#fcfcfb",
    muted: "#c4c2b9",
    seq: ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf"],
  },
} as const;

export type ChartColors = (typeof CHART)[Theme];

interface ThemeCtx {
  theme: Theme;
  toggle: () => void;
  colors: ChartColors;
}

const Ctx = createContext<ThemeCtx>({ theme: "dark", toggle: () => undefined, colors: CHART.dark });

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
