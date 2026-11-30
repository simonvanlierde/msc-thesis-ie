import { useEffect, useState } from "react";
import type { Mode } from "./palette";

/** Must match the key and the fallback chain in the script in public/theme.js. */
const KEY = "cooling-dashboard.theme";
const DARK_QUERY = "(prefers-color-scheme: dark)";

function savedMode(): Mode | null {
  try {
    const saved = localStorage.getItem(KEY);
    return saved === "light" || saved === "dark" ? saved : null;
  } catch {
    return null;
  }
}

function initialMode(): Mode {
  // index.html already resolved this before first paint — read it back rather than
  // recomputing, so React state and the painted theme can never disagree.
  const stamped = typeof document !== "undefined" ? document.documentElement.dataset.theme : null;
  if (stamped === "light" || stamped === "dark") return stamped;
  return typeof matchMedia !== "undefined" && matchMedia(DARK_QUERY).matches ? "dark" : "light";
}

/** Theme state: respects prefers-color-scheme, allows a manual override, persists it,
 *  and stamps `data-theme` on <html> so CSS variables switch. */
export function useTheme(): [Mode, () => void] {
  const [systemMode, setSystemMode] = useState<Mode>(initialMode);
  const [override, setOverride] = useState<Mode | null>(savedMode);
  const mode = override ?? systemMode;

  useEffect(() => {
    if (override || typeof matchMedia === "undefined") return;
    const preference = matchMedia(DARK_QUERY);
    const update = (event: MediaQueryListEvent) => setSystemMode(event.matches ? "dark" : "light");
    setSystemMode(preference.matches ? "dark" : "light");
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, [override]);

  useEffect(() => {
    document.documentElement.dataset.theme = mode;
  }, [mode]);

  // Persist only a deliberate choice: writing the OS-resolved theme on load would pin it.
  const toggle = () => {
    const next = mode === "dark" ? "light" : "dark";
    setOverride(next);
    try {
      localStorage.setItem(KEY, next);
    } catch {
      // The toggle still applies for this visit when the browser blocks storage.
    }
  };
  return [mode, toggle];
}
