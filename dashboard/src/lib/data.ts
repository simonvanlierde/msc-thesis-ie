// Load the static datasets produced by the Python build scripts. Each loads on its own, so a
// failed map or profile download leaves the rest of the page up.

import type { BuurtCollection, ScenariosData, TemporalData } from "./types";

const BASE = import.meta.env.BASE_URL;
// A stalled request otherwise leaves the page on "Loading…" with no way to retry.
const TIMEOUT_MS = 20_000;

async function getJSON<T>(name: string): Promise<T> {
  const res = await fetch(`${BASE}data/${name}`, { signal: AbortSignal.timeout(TIMEOUT_MS) });
  if (!res.ok) throw new Error(`Failed to load ${name}: ${res.status}`);
  return (await res.json()) as T;
}

/** Gates the first render: every section reads it. */
export const loadScenarios = () => getJSON<ScenariosData>("scenarios.json");
export const loadTemporal = () => getJSON<TemporalData>("temporal.json");
export const loadBuurten = () => getJSON<BuurtCollection>("cooling_by_buurt.geojson");
