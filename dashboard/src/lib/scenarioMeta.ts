// Narrative metadata per scenario for the 2050 comparison. The prose and the
// four assumption chips come from the 2024 thesis (KNMI '14/'21 climate deltas,
// §3.3.2 Table 26; grid carbon intensities Table 29; refrigerant GWPs Table 32; comfort
// thresholds §3.3.2.2) and the committed model inputs (parameters.toml).

import type { ScenarioKey } from "./types";

export type ScenarioKind = "now" | "soon" | "future";

export interface ScenarioMeta {
  kind: ScenarioKind;
  /** Short card title, e.g. "Low". */
  short: string;
  /** One-line character of the path. */
  tagline: string;
  /** Plain-language description a non-expert grasps without a chart. */
  blurb: string;
  /** Defining model assumptions (static inputs from parameters.toml). */
  assumptions: {
    warming: string;
    comfort: string;
    grid: string;
    refrigerant: string;
    stock?: string;
  };
}

export const SCENARIO_META: Record<ScenarioKey, ScenarioMeta> = {
  SQ: {
    kind: "now",
    short: "Today",
    tagline: "The city as it is",
    blurb:
      "The Hague needs 527 GWh of cooling a year, and 54% goes unmet. Offices make up 11% of the floor area but cause 54% of cooling demand and 79% of cooling emissions.",
    assumptions: {
      warming: "Baseline · 2021–2025",
      comfort: "Cools at 25 °C",
      // 2025 Dutch grid intensity (electricitymaps.com), used in parameters.toml [scenario."SQ"].
      grid: "262 g CO₂/kWh",
      refrigerant: "R-134A · GWP 1603",
    },
  },
  "2030": {
    kind: "soon",
    short: "2030",
    tagline: "Close, and mostly locked in",
    blurb:
      "Summers average 0.3 °C warmer, while grid emissions fall from 262 to 159 g CO₂/kWh and refrigerants shift to R-32. Cooling demand stays flat and total emissions drop 28%, to 13.3 kt.",
    assumptions: {
      warming: "+0.3 °C summer",
      comfort: "Cools at 25 °C",
      grid: "159 g CO₂/kWh",
      refrigerant: "R-32 · GWP 809",
    },
  },
  "2050_L": {
    kind: "future",
    short: "Low",
    tagline: "Adaptive comfort and clean grid",
    blurb:
      "Citywide demand drops 7% (even as residential demand rises), and emissions fall to a seventh of today's (2.6 kt).",
    assumptions: {
      warming: "+0.6 °C summer (KNMI low)",
      comfort: "Cools at 26 °C",
      grid: "29 g CO₂/kWh",
      refrigerant: "Natural · GWP 0",
      stock: "+21% new homes, −43% old offices",
    },
  },
  "2050_M": {
    kind: "future",
    short: "Medium",
    tagline: "Status-quo policy",
    blurb:
      "Demand grows 24% with the city, to 655 GWh, while announced grid cleanup cuts emissions 73%, to 4.9 kt.",
    assumptions: {
      warming: "+0.9 °C summer (KNMI mid)",
      comfort: "Cools at 25 °C",
      grid: "42 g CO₂/kWh",
      refrigerant: "Low-GWP · GWP ~1",
      stock: "+97% new homes, −23% old offices",
    },
  },
  "2050_H": {
    kind: "future",
    short: "High",
    tagline: "High growth and stalled cleanup",
    blurb:
      "Demand grows 79% and emissions reach 32.3 kt (1.8× today's) as grid cleanup stalls at 2030 levels.",
    assumptions: {
      warming: "+1.3 °C summer (KNMI high)",
      comfort: "Cools at 23 °C",
      grid: "159 g CO₂/kWh (stalls)",
      refrigerant: "EU F-gas ceiling · GWP 150",
      stock: "+182% new homes, −14% old offices",
    },
  },
};

/** The three 2050 paths, in low→high impact order — the fork's hero choices. */
export const PATHS_2050: ScenarioKey[] = ["2050_L", "2050_M", "2050_H"];

/** "Today" / "2030" / "2050 Low" — names a scenario for chart rows, pills and captions. */
export function scenarioLabel(k: ScenarioKey): string {
  const m = SCENARIO_META[k];
  return m.kind === "future" ? `2050 ${m.short}` : m.short;
}
