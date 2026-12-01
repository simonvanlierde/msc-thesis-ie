// Load the static datasets produced by the Python build scripts.

import type { BuurtCollection, ScenariosData, TemporalData } from "./types";

const BASE = import.meta.env.BASE_URL;
// A stalled request otherwise leaves the page on "Loading…" with no way to retry.
const TIMEOUT_MS = 20_000;

const request = (name: string) =>
  fetch(`${BASE}data/${name}`, { signal: AbortSignal.timeout(TIMEOUT_MS) });

async function parse<T>(res: Response, name: string): Promise<T> {
  if (!res.ok) throw new Error(`Failed to load ${name}: ${res.status}`);
  return (await res.json()) as T;
}

const getJSON = async <T>(name: string) => parse<T>(await request(name), name);

/** Null only when the file is absent (404); a network or server error still throws. */
async function getOptionalJSON<T>(name: string): Promise<T | null> {
  const res = await request(name);
  return res.status === 404 ? null : parse<T>(res, name);
}

export interface Datasets {
  scenarios: ScenariosData;
  temporal: TemporalData;
  buurten: BuurtCollection | null; // optional: absent until geodata is built
}

/** Everything the page needs to render its first screen. */
export async function loadDatasets(): Promise<Datasets> {
  const [scenarios, temporal, buurten] = await Promise.all([
    getJSON<ScenariosData>("scenarios.json"),
    getJSON<TemporalData>("temporal.json"),
    getOptionalJSON<BuurtCollection>("cooling_by_buurt.geojson"),
  ]);
  return { scenarios, temporal, buurten };
}
