// The committed public/data files against types.ts: a renamed or dropped key in a build script
// fails here instead of at runtime. Each shape below `satisfies` its type, so a change to
// types.ts that the shape does not follow fails tsc.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { elecFactors } from "./transform";
import type {
  Archetype,
  BuurtCollection,
  GhgStages,
  NumbersMovedStep,
  Scenario,
  ScenarioKey,
  ScenariosData,
  ScenarioTotals,
  TemporalData,
} from "./types";

type Kind = "string" | "number" | "object";
type Shape<T> = Record<keyof T, Kind>;

const SCENARIO_KEYS = Object.keys({
  SQ: 0,
  "2030": 0,
  "2050_L": 0,
  "2050_M": 0,
  "2050_H": 0,
} satisfies Record<ScenarioKey, 0>).sort();

const stages = {
  production_phase: "number",
  electricity: "number",
  refrigerant_leaks: "number",
  EoL_phase: "number",
} satisfies Shape<GhgStages>;
const totals = {
  floor_area_m2: "number",
  E_cooling_kWh: "number",
  electricity_kWh: "number",
  GHG_emissions_total_kgCO2eq: "number",
  ADP_kgSbeq: "number",
  CSI_kgSieq: "number",
} satisfies Shape<ScenarioTotals>;
const archetype = {
  ...totals,
  building_type: "string",
  energy_class: "string",
  use: "string",
  age: "string",
  form: "string",
  P_peak_kW: "number",
  ghg: "object",
} satisfies Shape<Archetype>;
const movedStep = {
  step: "string",
  label: "string",
  href: "string",
  floor_area_m2: "number",
  E_cooling_kWh: "number",
  electricity_kWh: "number",
  GHG_emissions_total_kgCO2eq: "number",
  ADP_kgSbeq: "number",
} satisfies Shape<NumbersMovedStep>;
const scenario = {
  label: "string",
  totals: "object",
  lca_by_stage: "object",
  archetypes: "object",
} satisfies Shape<Scenario>;
const scenariosMeta = {
  source: "string",
  ghg_stages: "object",
  categories: "object",
  scenario_order: "object",
  coverage_floor_area_share: "number",
  coincident_peak_kW: "number",
} satisfies Shape<ScenariosData["meta"]>;
const temporalTop = {
  meta: "object",
  hour_of_day: "object",
  months: "object",
  seasons: "object",
  uses: "object",
  diurnal_by_season: "object",
  monthly: "object",
  by_scenario: "object",
} satisfies Shape<TemporalData>;

type Json = Record<string, unknown>;

function shape(value: unknown, want: Record<string, Kind>, where: string): Json {
  if (typeof value !== "object" || value === null) throw new Error(`${where}: not an object`);
  for (const [key, kind] of Object.entries(want)) {
    const got = typeof (value as Json)[key];
    if (got !== kind) throw new Error(`${where}.${key}: expected ${kind}, got ${got}`);
  }
  return value as Json;
}

function sameKeys(got: unknown, want: string[], where: string) {
  const keys = Array.isArray(got) ? [...got].sort() : Object.keys(got ?? {}).sort();
  if (keys.join() !== want.join()) throw new Error(`${where}: [${keys}] is not [${want}]`);
}

function length(series: unknown, n: number, where: string) {
  if (!Array.isArray(series) || series.length !== n || series.some((v) => typeof v !== "number")) {
    throw new Error(`${where}: expected ${n} numbers`);
  }
}

function checkScenarios(data: unknown) {
  const d = shape(
    data,
    { meta: "object", scenarios: "object", numbers_moved: "object" },
    "scenarios",
  );
  for (const [i, step] of (d.numbers_moved as unknown[]).entries()) {
    shape(step, movedStep, `numbers_moved[${i}]`);
  }
  const meta = shape(d.meta, scenariosMeta, "meta");
  sameKeys(meta.scenario_order, SCENARIO_KEYS, "meta.scenario_order");
  sameKeys(meta.ghg_stages, Object.keys(stages).sort(), "meta.ghg_stages");
  sameKeys(d.scenarios, SCENARIO_KEYS, "scenarios");
  for (const k of SCENARIO_KEYS) {
    const s = shape((d.scenarios as Json)[k], scenario, k);
    shape(s.totals, totals, `${k}.totals`);
    shape(s.lca_by_stage, stages, `${k}.lca_by_stage`);
    for (const [i, a] of (s.archetypes as unknown[]).entries()) {
      const row = shape(a, archetype, `${k}.archetypes[${i}]`);
      shape(row.ghg, stages, `${k}.archetypes[${i}].ghg`);
      if (row.use !== "Residential" && row.use !== "Office") {
        throw new Error(`${k}.archetypes[${i}].use: ${row.use}`);
      }
    }
  }
}

function checkTemporal(data: unknown) {
  const t = shape(data, temporalTop, "temporal") as unknown as TemporalData;
  // TemporalView scales each use's profile by the matching elecFactors key.
  sameKeys(t.uses, Object.keys(elecFactors([])).sort(), "uses");
  const series = [...t.uses, "total"];
  for (const u of series) length(t.monthly[u], t.months.length, `monthly.${u}`);
  for (const season of t.seasons) {
    for (const u of series) {
      length(t.diurnal_by_season[season]?.[u], t.hour_of_day.length, `diurnal.${season}.${u}`);
    }
  }
  sameKeys(t.by_scenario, SCENARIO_KEYS, "by_scenario");
  for (const k of SCENARIO_KEYS) {
    const { monthly, heatwave } = t.by_scenario[k as ScenarioKey];
    for (const u of series) length(monthly?.[u], t.months.length, `${k}.monthly.${u}`);
    for (const u of t.uses) {
      length(heatwave?.series[u], heatwave.dates.length, `${k}.heatwave.${u}`);
    }
  }
}

function checkBuurten(data: unknown) {
  const fc = data as BuurtCollection;
  sameKeys(fc.metadata?.scenarios, SCENARIO_KEYS, "metadata.scenarios");
  // The map reads both metrics for every scenario (choropleth.ts); a missing one shows "no data".
  const props = Object.fromEntries(
    SCENARIO_KEYS.flatMap((k) =>
      [`${k}__E_cooling_kWh`, `${k}__floor_area_m2`].map((m) => [m, "number"]),
    ),
  );
  for (const [i, f] of fc.features.entries()) {
    shape(f.properties, { buurtcode: "string", buurtnaam: "string", ...props }, `features[${i}]`);
  }
}

const read = (name: string): unknown => JSON.parse(readFileSync(`public/data/${name}`, "utf8"));

describe("committed dashboard data matches types.ts", () => {
  const files = {
    "scenarios.json": checkScenarios,
    "temporal.json": checkTemporal,
    "cooling_by_buurt.geojson": checkBuurten,
  };

  it.each(Object.entries(files))("%s", (name, check) => {
    expect(() => check(read(name))).not.toThrow();
  });

  // One renamed key per file: the check must notice each.
  it.each([
    ["scenarios.json", "electricity_kWh", checkScenarios],
    ["scenarios.json", "step", checkScenarios],
    ["temporal.json", "by_scenario", checkTemporal],
    ["cooling_by_buurt.geojson", "buurtnaam", checkBuurten],
    ["cooling_by_buurt.geojson", "SQ__E_cooling_kWh", checkBuurten],
  ] as const)("%s fails when a builder renames %s", (name, key, check) => {
    const text = readFileSync(`public/data/${name}`, "utf8");
    expect(text).toContain(`"${key}"`);
    const renamed = JSON.parse(text.replaceAll(`"${key}"`, `"${key}_renamed"`));
    expect(() => check(renamed)).toThrow(key);
  });
});
