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
  /** The four defining model assumptions, as chips. Static scenario inputs, not outputs. */
  assumptions: { warming: string; comfort: string; grid: string; refrigerant: string };
  /** The full assumption list behind the chips (data/input/parameters/parameters.toml),
   *  for the card's disclosure. Only the 2050 paths have one. */
  details?: string[];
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
      "Indoor cooling starts at 26 °C, old office floor area shrinks 43%, the grid runs near-clean, and refrigerants have zero warming potential. Citywide demand drops 7% (even as residential demand rises), and emissions fall to a seventh of today's (2.6 kt).",
    assumptions: {
      warming: "+0.6 °C summer",
      comfort: "Cools at 26 °C",
      grid: "29 g CO₂/kWh",
      refrigerant: "Natural · GWP 0",
    },
    details: [
      "Summers +0.6 °C over the 2021–2025 baseline (KNMI '14/'21 low-emission delta)",
      "Adaptive comfort: cooling starts once indoor temperature passes 26 °C",
      "Near-clean grid at 29 g CO₂ per kWh",
      "Natural refrigerants with zero global warming potential (GWP 0)",
      "New residential floor area grows 21%; old office floor area shrinks 43%",
    ],
  },
  "2050_M": {
    kind: "future",
    short: "Medium",
    tagline: "Status-quo policy",
    blurb:
      "Comfort stays at 25 °C and the electricity grid cleans up at the announced regional pace. Demand grows 24% with the city, to 655 GWh, while the cleaner grid cuts emissions 73%, to 4.9 kt.",
    assumptions: {
      warming: "+0.9 °C summer",
      comfort: "Cools at 25 °C",
      grid: "42 g CO₂/kWh",
      refrigerant: "Low-GWP · GWP ~1",
    },
    details: [
      "Summers +0.9 °C over the 2021–2025 baseline (KNMI '14/'21 middle delta)",
      "Comfort unchanged: cooling starts once indoor temperature passes 25 °C",
      "Grid at 42 g CO₂ per kWh, following announced decarbonisation plans",
      "Low-GWP refrigerants (global warming potential ≈ 1)",
      "New residential floor area nearly doubles (+97%); old office floor area shrinks 23%",
    ],
  },
  "2050_H": {
    kind: "future",
    short: "High",
    tagline: "High growth and stalled cleanup",
    blurb:
      "Summers run +1.3 °C hotter and indoor cooling starts earlier, at 23 °C. Grid cleanup stalls at 2030 levels, and refrigerants sit at the EU F-gas ceiling (GWP 150). Cooling demand grows 79% and emissions reach 32.3 kt, 1.8 times today's.",
    assumptions: {
      warming: "+1.3 °C summer",
      comfort: "Cools at 23 °C",
      grid: "159 g CO₂/kWh · stalls",
      refrigerant: "F-gas ceiling · GWP 150",
    },
    details: [
      "Summers +1.3 °C over the 2021–2025 baseline (KNMI '14/'21 high-emission delta)",
      "Stricter comfort: cooling starts once indoor temperature passes 23 °C",
      "Grid decarbonisation stalls at 2030 levels (159 g CO₂ per kWh)",
      "Refrigerants at GWP 150, the legal ceiling under Reg. (EU) 2024/573",
      "New residential floor area nearly triples (+182%); old office floor area shrinks 14%",
    ],
  },
};

/** The three 2050 paths, in low→high impact order — the fork's hero choices. */
export const PATHS_2050: ScenarioKey[] = ["2050_L", "2050_M", "2050_H"];

/** "Today" / "2030" / "2050 Low" — names a scenario for chart rows, pills and captions. */
export function scenarioLabel(k: ScenarioKey): string {
  const m = SCENARIO_META[k];
  return m.kind === "future" ? `2050 ${m.short}` : m.short;
}
